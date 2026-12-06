"""Protocol checks use synthetic identifiers only; no real forecasts or GPU run."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import unittest


try:
    import jeet_forecast_v1
    CODE = Path(jeet_forecast_v1.__file__).resolve().parent
except ImportError:
    CODE = Path(__file__).resolve().parents[2] / "code/jeet_forecast_v1"
PAYLOAD = CODE.parents[1]
SPEC = importlib.util.spec_from_file_location("tested_protocol", PAYLOAD / "code/jeet_forecast_v1/protocol.py")
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)
RUNTIME = {"python": "3.10.10", "torch": "2.5.1+cu121", "neuralforecast": "3.1.9",
           "pytorch-lightning": "2.5.6", "numpy": "1.26.4", "cuda_available": True,
           "gpu_name": "synthetic metadata only", "gpu_free_bytes": 1234567}
DATA = {"train": {"value_mask_window_digest": "a" * 64},
        "monitor": {"value_mask_window_digest": "b" * 64},
        "membership_sha256": "c" * 64, "root": "D:\\jeet_eweld"}
SOURCE = {"fingerprint": "d" * 64, "files": [{"path": "relative/runtime.py", "sha256": "e" * 64}],
          "source_root": "D:\\jeet_eweld\\eweld\\code", "created_at": "2026-12-05T00:00:00Z"}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.settings = P.default_settings()
        self.settings["device"] = "gpu"

    def job(self, *, settings=None, model="dlinear", seed=42, method="global", cluster=None,
            data=None, source=None, runtime=None, ids=None, technical_only=False,
            anchor_state_path=None, anchor_state_sha256=None):
        count = 156 if method == "global" else P.CLUSTER_SIZES[cluster]
        if ids is None:
            ids = ["U" + str(i) for i in range(1, count + 1)]
        if method in ("full_ft", "l2sp") and anchor_state_path is None:
            anchor_state_path = "D:\\jeet_eweld\\states\\best.pt"
            anchor_state_sha256 = "f" * 64
        return P.make_job_spec(settings or self.settings, model, seed, method, cluster, ids,
                               data or DATA, source or SOURCE, runtime or RUNTIME,
                               anchor_state_path, anchor_state_sha256, technical_only)

    def test_actual_master_caps_and_alphas_and_source_rates(self):
        master = json.loads((PAYLOAD / "configs/forecast_k3_8model_v1/authority/EWELD_K3_8MODEL_EXPERIMENT_CONTRACT.json").read_text())
        original = CODE / "vendor/jeet_original/config"
        global_cfg = json.loads((original / "stage07_adaptive_global.json").read_text())
        local_cfg = json.loads((original / "stage08_adaptation_shrinkage.json").read_text())
        for row in master["initial_budget_reference"]:
            entry = self.settings["models"][row["model"]]
            for key in ("global_cap", "local_cap", "l2sp_alpha"):
                self.assertEqual(entry[key], row[key])
            self.assertEqual(entry["base_learning_rate"], global_cfg["learning_rates"][row["model"]])
            self.assertEqual(entry["global_training"]["val_check_steps"], global_cfg["val_check_steps"])
            self.assertEqual(entry["local_training"]["val_check_steps"], local_cfg["training"]["val_check_steps"])
        self.assertEqual(self.settings["fixed_lr_schedule"],
                         {k:global_cfg["fixed_lr_schedule"][k] for k in ("kind", "step_size", "gamma")})

    def test_complete_matrix_and_prespecified_order(self):
        rows = P.job_plan(self.settings)
        self.assertEqual(len(rows), 240)
        self.assertEqual(len({r["job_id"] for r in rows}), 240)
        self.assertEqual(sum(r["method"] == "global" for r in rows), 24)
        self.assertEqual([r["job_id"] for r in rows[:5]], [
            "dlinear_seed42_global_all", "dlinear_seed42_scratch_c0", "dlinear_seed42_full_ft_c0",
            "dlinear_seed42_l2sp_c0", "dlinear_seed42_scratch_c1"])
        self.assertEqual(rows[79]["job_id"], "nhits_seed42_l2sp_c2")
        self.assertEqual(rows[80]["job_id"], "dlinear_seed123_global_all")
        self.assertEqual(rows[-1]["job_id"], "nhits_seed777_l2sp_c2")
        self.assertTrue(all(not r["neural_fit_completed"] for r in rows))

    def test_all_models_share_local_caps_and_batches_with_method_specific_lr(self):
        for model in P.MODELS:
            with self.subTest(model=model):
                g = self.job(model=model)
                locals_ = [self.job(model=model, method=m, cluster=0) for m in P.LOCAL_METHODS]
                self.assertEqual({r["max_steps"] for r in locals_}, {self.settings["models"][model]["local_cap"]})
                self.assertTrue(all(r["batch_profile"] == g["batch_profile"] for r in locals_))
                self.assertEqual(locals_[0]["learning_rate"], g["learning_rate"])
                self.assertEqual(locals_[1]["learning_rate"], g["learning_rate"] * .2)
                self.assertEqual(locals_[2]["learning_rate"], g["learning_rate"] * .2)
                self.assertEqual([r["alpha"] for r in locals_[:2]], [0., 0.])
                self.assertEqual(locals_[2]["alpha"], self.settings["models"][model]["l2sp_alpha"])

    def test_smoke_has_distinct_identity_and_prespecified_scope(self):
        final = self.job()
        smoke = self.job(technical_only=True)
        self.assertNotEqual(final["fingerprint"], smoke["fingerprint"])
        self.assertEqual((smoke["max_steps"], smoke["val_check_steps"], smoke["checkpoint_interval_steps"]), (50, 50, 10))
        local = self.job(method="scratch", cluster=0, technical_only=True)
        self.assertEqual((local["max_steps"], local["val_check_steps"], local["checkpoint_interval_steps"]), (20, 20, 10))
        self.assertEqual(smoke["fixed_lr_schedule"], final["fixed_lr_schedule"])
        with self.assertRaises(P.ProtocolError):
            self.job(seed=123, technical_only=True)
        with self.assertRaises(P.ProtocolError):
            self.job(method="scratch", cluster=1, technical_only=True)

    def test_portable_paths_times_and_hardware_do_not_change_content_identity(self):
        before = self.job(method="full_ft", cluster=0)
        data = copy.deepcopy(DATA); data["root"] = "E:\\office\\jeet_eweld"
        source = copy.deepcopy(SOURCE); source["source_root"] = "E:\\office\\jeet_eweld\\code"
        source["created_at"] = "2026-12-07T09:00:00Z"
        runtime = dict(RUNTIME, gpu_name="different GPU", gpu_free_bytes=999,
                       python_executable="E:\\office\\python.exe", observed_at="2026-12-07")
        after = self.job(method="full_ft", cluster=0, data=data, source=source, runtime=runtime,
                         anchor_state_path="E:\\office\\jeet_eweld\\states\\best.pt", anchor_state_sha256="f" * 64)
        self.assertEqual(before["fingerprint"], after["fingerprint"])
        self.assertNotEqual(before["anchor_state_path"], after["anchor_state_path"])

    def test_changed_data_source_anchor_or_runtime_package_changes_identity(self):
        before = self.job(method="l2sp", cluster=0)
        data = copy.deepcopy(DATA); data["train"]["value_mask_window_digest"] = "1" * 64
        source = copy.deepcopy(SOURCE); source["fingerprint"] = "2" * 64
        variants = [self.job(method="l2sp", cluster=0, data=data),
                    self.job(method="l2sp", cluster=0, source=source),
                    self.job(method="l2sp", cluster=0, runtime=dict(RUNTIME, numpy="1.26.3")),
                    self.job(method="l2sp", cluster=0, anchor_state_path="D:\\a.pt", anchor_state_sha256="3" * 64)]
        self.assertTrue(all(r["fingerprint"] != before["fingerprint"] for r in variants))

    def test_fixed_member_order_is_bound_not_silently_sorted(self):
        before = self.job()
        ids = list(reversed(before["ids"]))
        after = self.job(ids=ids)
        self.assertEqual(after["ids"], ids)
        self.assertNotEqual(before["fingerprint"], after["fingerprint"])
        with self.assertRaises(P.ProtocolError):
            self.job(ids=ids[:-1])
        ids[-1] = ids[0]
        with self.assertRaises(P.ProtocolError):
            self.job(ids=ids)

    def test_unresolved_auto_and_unpinned_private_api_rejected(self):
        settings = P.default_settings()
        with self.assertRaises(P.ProtocolError):
            self.job(settings=settings)
        for field, wrong in (("python", "3.11.5"), ("torch", "2.6.0"),
                             ("neuralforecast", "3.2.0"), ("pytorch-lightning", "2.6.0")):
            with self.subTest(field=field), self.assertRaises(P.ProtocolError):
                self.job(runtime=dict(RUNTIME, **{field: wrong}))

    def test_package_version_mapping_and_path_named_python_distinguished(self):
        nested = {"packages": RUNTIME, "python_executable": "C:\\python.exe"}
        self.assertEqual(self.job(runtime=nested)["fingerprint"], self.job()["fingerprint"])
        with self.assertRaises(P.ProtocolError):
            self.job(runtime=dict(RUNTIME, python="C:\\python.exe"))

    def test_cpu_device_is_explicit_different_scientific_execution(self):
        settings = copy.deepcopy(self.settings); settings["device"] = "cpu"
        cpu = self.job(settings=settings)
        self.assertEqual(cpu["device"], "cpu")
        self.assertNotEqual(cpu["fingerprint"], self.job()["fingerprint"])

    def test_counts_and_filename_alone_are_not_data_identity(self):
        with self.assertRaises(P.ProtocolError):
            self.job(data={"n": 156, "K": 3, "file": "EWELD.zip"})
        with self.assertRaises(P.ProtocolError):
            self.job(source="D:\\source")
        with self.assertRaises(P.ProtocolError):
            self.job(source={"D:\\source\\run.py": "a" * 64})

    def test_model_matrix_history_units_and_zero_rules_cannot_silently_change(self):
        for field, change in (("history", 168), ("unit", "kW"), ("seeds", [42]),
                              ("prediction_clipping", "nonnegative"), ("history_presence_fraction", 1.0),
                              ("minimum_cluster_policy", {"warning_threshold":20, "hard_gate":True, "new_hard_floor":None})):
            with self.subTest(field=field), self.assertRaises(P.ProtocolError):
                settings = copy.deepcopy(self.settings); settings[field] = change
                P.validate_settings(settings)
        settings = copy.deepcopy(self.settings); del settings["models"]["nhits"]
        with self.assertRaises(P.ProtocolError):
            P.validate_settings(settings)
        settings = copy.deepcopy(self.settings); settings["models"]["xgboost"] = settings["models"]["nlinear"]
        with self.assertRaises(P.ProtocolError):
            P.validate_settings(settings)

    def test_same_local_policy_cannot_receive_hidden_method_specific_override(self):
        for key, value in (("scratch_cap", 50), ("full_ft_learning_rate", .01),
                           ("local_batch_profile", {"batch_size":1})):
            settings = copy.deepcopy(self.settings); settings["models"]["dlinear"][key] = value
            with self.subTest(key=key), self.assertRaises(P.ProtocolError):
                P.validate_settings(settings)

    def test_bounded_revision_has_explicit_source_diff_and_no_unrelated_model_invalidation(self):
        settings = copy.deepcopy(self.settings)
        settings["models"]["dlinear"]["global_cap"] = 6000
        with self.assertRaises(P.ProtocolError):
            P.validate_settings(settings)
        settings["budget_revision"] = {"revision_id":"MONITOR_LATE_GAIN_01", "reason":"Observed late MONITOR improvement",
            "evidence_phase":"MONITOR_OR_DEV", "recorded_before_test":True, "recorded_before_freeze":True}
        revised = P.validate_settings(settings, frozen=True)
        self.assertEqual(len(revised["source_reference_differences"]), 1)
        changed = self.job(settings=revised)
        self.assertEqual(changed["max_steps"], 6000)
        self.assertEqual(changed["fixed_lr_schedule"]["step_size"], 2500)
        self.assertNotEqual(changed["fingerprint"], self.job()["fingerprint"])
        self.assertEqual(self.job(model="nlinear", settings=revised)["fingerprint"], self.job(model="nlinear")["fingerprint"])

    def test_budget_revision_cannot_be_test_selected_or_unrecorded_after_freeze(self):
        settings = copy.deepcopy(self.settings); settings["models"]["nhits"]["l2sp_alpha"] = .01
        settings["budget_revision"] = {"revision_id":"R1", "reason":"test chosen", "evidence_phase":"TEST",
            "recorded_before_test":False, "recorded_before_freeze":False}
        with self.assertRaises(P.ProtocolError):
            P.validate_settings(settings)
        settings["budget_revision"].update(evidence_phase="MONITOR_OR_DEV", recorded_before_test=True)
        with self.assertRaises(P.ProtocolError):
            P.validate_settings(settings, frozen=True)

    def test_multivariate_adapter_records_masked_channel_without_reducing_series(self):
        spec = self.job(model="itransformer", method="scratch", cluster=2)
        self.assertEqual(len(spec["ids"]), 42)
        self.assertEqual(spec["batch_profile"]["batch_size"], 156)
        rule = spec["multivariate_mask_adapter"]["inactive_all_history_missing_channel"]
        self.assertEqual(rule, {"normalizer_shift":0., "normalizer_scale":1., "normalized_history":0.,
                                "history_mask":0, "target_mask":0})
        self.assertEqual(spec["sampling_policy"]["counter_seed"], ["neural_seed", "optimizer_global_step", 20261205])
        self.assertIsNone(self.job()["multivariate_mask_adapter"])

    def test_anchor_injection_and_wrong_seed_or_cluster_rejected(self):
        with self.assertRaises(P.ProtocolError):
            self.job(anchor_state_path="D:\\a.pt", anchor_state_sha256="a" * 64)
        for seed in (0, 1, 2024):
            with self.assertRaises(P.ProtocolError):
                self.job(seed=seed)
        with self.assertRaises(P.ProtocolError):
            self.job(cluster=0)

    def test_template_is_complete_json_and_functions_do_not_mutate_input(self):
        original = copy.deepcopy(self.settings)
        self.job(); P.job_plan(self.settings); P.validate_settings(self.settings)
        self.assertEqual(self.settings, original)
        template = json.loads((PAYLOAD / "configs/forecast_k3_8model_v1/EXECUTION_CONTRACT_TEMPLATE.json").read_text())
        self.assertEqual(template, P.default_settings())
        self.assertEqual(template["training_status_policy"]["planned_neural_states_before_verified_reuse"], 240)
        self.assertFalse(template["local_measurements"]["status"] == "PASS")


if __name__ == "__main__":
    unittest.main()
