"""Bounded, synthetic GPU evidence fixtures; no live GPU/process queries."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from jeet_portable import common, gpu_observer


def query(text="", exit_code=0):
    return {"arguments": ["fixture"], "started_utc": "2026-12-04T00:00:00+00:00",
            "timeout_seconds": 20, "exit_code": exit_code, "text": text,
            "error_type": None, "error": None, "elapsed_seconds": 0.0}


EMPTY_XML = """<?xml version="1.0"?><nvidia_smi_log><driver_version>fixture</driver_version>
<attached_gpus>1</attached_gpus><gpu id="fixture-pci"><uuid>GPU-fixture</uuid>
<product_name>Fixture GPU</product_name><driver_model><current_dm>WDDM</current_dm></driver_model>
<processes/></gpu></nvidia_smi_log>"""
BUSY_XML = EMPTY_XML.replace("<processes/>", """<processes>
<process_info><pid>101</pid><type>C+G</type><process_name>explorer.exe</process_name><used_memory>N/A</used_memory></process_info>
<process_info><pid>202</pid><type>C</type><process_name>python.exe</process_name><used_memory>N/A</used_memory></process_info>
</processes>""")


class PreparationGpuObserverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="eweld-gpu-observer-fixture-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "reports"
        self.purpose = "preflight_runtime"
        self.lease = {"name": common.GPU_MUTEX_NAME, "purpose": self.purpose,
                      "dataset": common.DATASET_ID, "cooperative_only": True,
                      "pid": os.getpid()}

    def observe(self, csv_result, xml_result, psutil_module=None):
        if psutil_module is None:
            psutil_module = types.SimpleNamespace(Process=lambda pid: types.SimpleNamespace(name=lambda: f"fixture_{pid}.exe"))
        with mock.patch.object(gpu_observer, "_capture", side_effect=[csv_result, xml_result]) as capture, \
                mock.patch.object(gpu_observer.importlib, "import_module", return_value=psutil_module):
            report = gpu_observer.observe_gpu_for_preparation(self.directory, self.purpose, self.lease)
        self.assertEqual(capture.call_count, 2)
        self.assertEqual(capture.call_args_list[1].args[0], ["nvidia-smi", "-q", "-x"])
        return report

    def test_busy_contexts_are_recorded_without_claiming_training_or_exclusivity(self):
        csv_text = 'GPU-fixture, 101, "C:\\Some, Folder\\explorer.exe", N/A\nGPU-fixture, 202, python.exe, N/A\n'
        process_api = mock.Mock()
        process_api.Process.side_effect = lambda pid: types.SimpleNamespace(name=lambda: {101: "explorer.exe", 202: "python.exe"}[pid])
        report = self.observe(query(csv_text), query(BUSY_XML), process_api)
        self.assertEqual(report["observation_status"], "OBSERVED")
        self.assertEqual(report["observed_gpu_process_count"], 2)
        self.assertEqual(report["other_process_ids"], [101, 202])
        self.assertEqual(process_api.Process.call_args_list, [mock.call(101), mock.call(202)])
        self.assertEqual(report["gpu_and_context_details"]["rows"][0]["context_type_raw"], "C+G")
        self.assertEqual(report["gpu_and_context_details"]["rows"][0]["used_gpu_memory_raw"], "N/A")
        self.assertEqual(report["compute_process_rows"]["rows"][0]["used_gpu_memory_raw"], "N/A")
        self.assertFalse(report["training_exclusivity_verified"])
        self.assertFalse(report["training_performed"])
        self.assertEqual(report["actual_fits"], 0)
        self.assertFalse(report["policy_details"]["training_permission_granted"])
        self.assertFalse(report["design_basis"]["statement_is_current_runtime_measurement"])
        saved = json.loads((self.directory / "GPU_OBSERVATION.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, report)
        self.assertEqual((self.directory / "nvidia_smi_compute_apps.txt").read_text(), csv_text)
        self.assertEqual((self.directory / "nvidia_smi_query_xml.txt").read_text(), BUSY_XML)

    def test_successful_empty_queries_are_distinguished_from_unknown(self):
        report = self.observe(query(), query(EMPTY_XML))
        self.assertEqual(report["observation_status"], "OBSERVED")
        self.assertEqual(report["other_process_ids"], [])
        self.assertEqual(report["observed_gpu_process_count"], 0)
        self.assertEqual(report["os_process_names"]["status"], "NOT_NEEDED")
        self.assertFalse(report["empty_pid_list_proves_gpu_is_idle"])

    def test_both_failed_queries_record_unknown_and_preserve_raw_errors(self):
        report = self.observe(query("driver failed\n", 9), query("timed out partial\n", None))
        self.assertEqual(report["observation_status"], "UNKNOWN")
        self.assertEqual(report["other_process_ids"], [])
        self.assertTrue(report["compute_process_rows"]["errors"])
        self.assertTrue(report["gpu_and_context_details"]["errors"])
        self.assertEqual(report["nvidia_smi_compute_processes"]["exit_code"], 9)
        self.assertFalse(report["empty_pid_list_proves_gpu_is_idle"])

    def test_malformed_csv_and_xml_are_not_recorded_as_successful_empty_queries(self):
        report = self.observe(query("GPU-fixture, 202, python.exe, N/A\ninvalid,row\n"), query("not XML"))
        self.assertEqual(report["observation_status"], "PARTIAL")
        self.assertEqual(report["other_process_ids"], [202])
        self.assertEqual(report["compute_process_rows"]["status"], "PARTIAL")
        self.assertEqual(report["gpu_and_context_details"]["status"], "UNKNOWN")

    def test_training_or_unknown_purpose_rejected_before_queries_or_writes(self):
        with mock.patch.object(gpu_observer, "_capture") as capture:
            for purpose in ("train", "fit", "prediction", "unknown"):
                with self.subTest(purpose=purpose), self.assertRaises(common.PortableError):
                    gpu_observer.observe_gpu_for_preparation(self.directory, purpose, self.lease)
            capture.assert_not_called()
        self.assertFalse(self.directory.exists())

    def test_missing_or_mismatched_lease_rejected_before_queries_or_writes(self):
        variants = [None, {}, dict(self.lease, name="different"), dict(self.lease, purpose="train"),
                    dict(self.lease, dataset="VEA"), dict(self.lease, cooperative_only=False),
                    dict(self.lease, pid=os.getpid() + 1)]
        with mock.patch.object(gpu_observer, "_capture") as capture:
            for lease in variants:
                with self.subTest(lease=lease), self.assertRaises(common.PortableError):
                    gpu_observer.observe_gpu_for_preparation(self.directory, self.purpose, lease)
            capture.assert_not_called()
        self.assertFalse(self.directory.exists())

    def test_missing_psutil_does_not_erase_gpu_observation(self):
        with mock.patch.object(gpu_observer, "_capture", side_effect=[query("GPU-fixture, 202, python.exe, N/A\n"), query(BUSY_XML)]), \
                mock.patch.object(gpu_observer.importlib, "import_module", side_effect=ImportError("fixture missing")):
            report = gpu_observer.observe_gpu_for_preparation(self.directory, self.purpose, self.lease)
        self.assertEqual(report["observation_status"], "OBSERVED")
        self.assertEqual(report["os_process_names"]["status"], "UNAVAILABLE")
        self.assertEqual(report["other_process_ids"], [101, 202])

    def test_constructor_scope_uses_same_lease_boundary(self):
        self.purpose = "eight_model_constructor_probe"
        self.lease["purpose"] = self.purpose
        report = self.observe(query(), query(EMPTY_XML))
        self.assertEqual(report["purpose"], self.purpose)
        self.assertFalse(report["policy_details"]["training_runner_may_reuse_this_policy"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
