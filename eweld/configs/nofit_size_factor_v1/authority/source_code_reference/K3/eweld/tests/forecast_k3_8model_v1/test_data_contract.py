"""Bounded pure NumPy checks; synthetic calendar caches, no model fitting.

Run with both payload/repository/eweld/code and the existing portable code on
PYTHONPATH. Nothing here reads raw EWELD or trains a neural model.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from jeet_forecast_v1.common import ForecastError, HOUR_NS, MODELS
from jeet_forecast_v1.data import PreparedInputs, ROLES, array_hash, timestamp_ns
from jeet_forecast_v1.predictions import bank_status, load_prediction


IDS = ["U1", "U2", "U10"]
BASE = timestamp_ns("2018-01-01")
FP = "synthetic_preparation_identity_not_real_eweld"


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2), encoding="utf-8")


def put_csv(path, records, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def idx(date):
    return (timestamp_ns(date) - BASE) // HOUR_NS


class SyntheticPreparation:
    """Three synthetic companies, one in each K3; full calendar grid metadata."""
    authority = {"input_identities": {}}

    def __init__(self, root):
        self.root = Path(root)
        self.prep = self.root / "eweld/cache/preparations/synthetic_fixture"
        self.prep.mkdir(parents=True)
        self.rows = {}
        self.arrays = {}
        pointer = {
            "status": "PREPARATION_READY",
            "preparation_relative_path": self.prep.relative_to(self.root).as_posix(),
            "preparation_fingerprint": FP,
            "cohort_fingerprint": "synthetic_cohort",
            "partition_fingerprint": "synthetic_k3",
            "portable_preparation_fingerprint": "synthetic_portable",
        }
        put_json(self.root / ".local/CURRENT_PREPARATION.json", pointer)
        protocol = {
            "history_hours": 504, "horizon_hours": 24,
            "origin_step_hours": 24, "cutoff_hour": 0,
            "primary_window_policy": "masked_no_imputation",
            "minimum_history_presence_fraction": .95,
            "hourly_aggregation": "sum_exactly_four_unique_aligned_finite_quarters",
            "mask_meaning": "published_released_value_exists_not_original_observation",
            "splits": ROLES,
        }
        put_json(self.prep / "preparation_summary.json", {"data_protocol": protocol})
        # Cohort input order is deliberately not model channel order.
        put_csv(self.prep / "cohort.csv", [{"unique_id": u} for u in reversed(IDS)], ["unique_id"])
        put_csv(self.prep / "partition/membership.csv",
                [{"unique_id": u, "cluster_label": i} for i, u in enumerate(IDS)],
                ["unique_id", "cluster_label"])
        for number, uid in enumerate(IDS, 1):
            for directory, start, end, offset in (
                ("hourly_pretest", "2018-01-01", "2021-01-01", 10),
                ("hourly_test2021", "2021-01-01", "2022-01-01", 1000),
            ):
                length = (timestamp_ns(end) - timestamp_ns(start)) // HOUR_NS
                y = offset + number + (np.arange(length, dtype=np.float64) % 97) / 10
                mask = np.ones(length, dtype=np.uint8)
                self.arrays[directory, uid] = dict(
                    unique_id=np.array(uid), grid_start=np.array(start),
                    grid_end_exclusive=np.array(end), preparation_fingerprint=np.array(FP),
                    y=y, released_mask=mask,
                )
                self.flush_array(directory, uid, refresh=False)
        for role in ROLES:
            self.rows[role] = []
        for uid in IDS:
            for day in range(22, 29):
                self.add_row("train", uid, f"2018-01-{day:02d}")
            for date in ("2020-01-01", "2020-01-07", "2020-01-08"):
                self.add_row("monitor", uid, date)
            for date in ("2021-01-01", "2021-12-31"):
                self.add_row("test", uid, date)
        for uid, dates in {
            "U1": ("2020-07-01", "2020-07-02", "2020-07-08"),
            "U2": ("2020-07-02", "2020-07-03"),
            "U10": ("2020-07-01", "2020-07-03"),
        }.items():
            for date in dates:
                self.add_row("selection", uid, date)
        for role in ROLES:
            self.flush_rows(role, refresh=False)
        self.refresh_manifest()

    def add_row(self, role, uid, date):
        self.rows[role].append(dict(unique_id=uid, origin=date,
            origin_index=int(idx(date)), split=role, primary_eligible=1))

    def flush_rows(self, role, refresh=True):
        put_csv(self.prep / f"windows_{role}.csv", self.rows[role],
                ["unique_id", "origin", "origin_index", "split", "primary_eligible"])
        if refresh:
            self.refresh_manifest()

    def flush_array(self, directory, uid, refresh=True):
        path = self.prep / directory / (uid + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.arrays[directory, uid])
        if refresh:
            self.refresh_manifest()

    def refresh_manifest(self):
        entries = {p.relative_to(self.prep).as_posix(): digest_file(p)
                   for p in self.prep.rglob("*")
                   if p.is_file() and p.name != "preparation_manifest.json"}
        put_json(self.prep / "preparation_manifest.json", {"status": "COMPLETE", "artifacts_sha256": entries})

    def reader(self, allow_test=False):
        return PreparedInputs(self.root, self.authority, allow_test=allow_test, strict=False)


class DataContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="eweld_synthetic_data_")
        self.addCleanup(self.temp.cleanup)
        self.fixture = SyntheticPreparation(self.temp.name)

    def test_01_test_values_and_keys_are_sealed_in_pretest_reader(self):
        reader = self.fixture.reader()
        reader.bank(IDS, "train")
        reader.bank(IDS, "monitor")
        reader.bank(IDS, "selection")
        for operation in (
            lambda: reader.window_rows("test"),
            lambda: reader.series("U1", "test"),
            lambda: reader.checked("windows_test.csv"),
            lambda: reader.checked("hourly_test2021/U1.npz"),
        ):
            with self.subTest(operation=operation):
                with self.assertRaises(ForecastError):
                    operation()
        accessed = [r["relative_path"] for r in reader.audit()["access_log"]]
        self.assertFalse(any("test2021" in x or x == "windows_test.csv" for x in accessed))
        self.assertFalse(reader.audit()["test_value_access_allowed"])
        self.assertFalse(reader.audit()["raw_preparation_or_reclustering_performed"])
        allowed = self.fixture.reader(allow_test=True).bank(IDS, "test")
        self.assertEqual(allowed.n_univariate, 6)
        # Jan1 target uses 2021; its whole history comes from preceding pretest cache.
        batch = allowed.get_batch([0])
        self.assertLess(batch["history"].max(), 100)
        self.assertGreater(batch["target"].min(), 1000)
        self.assertEqual(allowed.customer("U1")["origins_ns"][-1], timestamp_ns("2021-12-31"))

    def test_02_history95_keeps_479_and_rejects_478_released_hours(self):
        arr = self.fixture.arrays["hourly_pretest", "U1"]
        origin = idx("2018-01-22")
        arr["released_mask"][origin-504:origin-504+25] = 0
        arr["y"][origin-504:origin-504+25] = 0
        self.fixture.flush_array("hourly_pretest", "U1")
        bank = self.fixture.reader().bank(IDS, "train")
        batch = bank.get_batch([0])
        self.assertEqual(batch["mask"].sum(), 479)
        self.assertTrue(np.all(batch["history"][batch["mask"] == 0] == 0))
        self.assertEqual(bank.summary["history_imputed_hours"], 0)
        arr["released_mask"][25] = 0
        arr["y"][25] = 0
        self.fixture.flush_array("hourly_pretest", "U1")
        with self.assertRaisesRegex(ForecastError, "mask contract"):
            self.fixture.reader().bank(IDS, "train")

    def test_03_observed_zero_and_signed_targets_preserved_missing_target_rejected(self):
        origin = idx("2020-07-01")
        arr = self.fixture.arrays["hourly_pretest", "U1"]
        arr["y"][origin:origin+2] = [0, -3]
        self.fixture.flush_array("hourly_pretest", "U1")
        bank = self.fixture.reader().bank(IDS, "selection")
        target = bank.customer("U1")["y"][0]
        np.testing.assert_array_equal(target[:2], [0, -3])
        self.assertGreater(bank.summary["zero_target_hours"], 0)
        self.assertGreater(bank.summary["negative_target_hours"], 0)
        batch = bank.get_batch([0])
        self.assertTrue(batch["target_mask"].all())
        np.testing.assert_array_equal(batch["target"][0, :2, 0], [0, -3])
        arr["released_mask"][origin] = 0
        self.fixture.flush_array("hourly_pretest", "U1")
        with self.assertRaisesRegex(ForecastError, "mask contract"):
            self.fixture.reader().bank(IDS, "selection")

    def test_04_fixed_roles_daily_origins_and_target_boundaries(self):
        fields = [
            ("origin", "2021-01-01", "origin_index", idx("2021-01-01")),
            ("origin", "2020-07-01T01:00", "origin_index", idx("2020-07-01T01:00")),
            ("split", "test", None, None),
            ("origin_index", idx("2020-07-01") + 1, None, None),
            ("primary_eligible", 0, None, None),
        ]
        original = self.fixture.rows["selection"][0].copy()
        for k, v, k2, v2 in fields:
            with self.subTest(field=k, value=v):
                changed = original.copy()
                changed[k] = v
                if k2:
                    changed[k2] = v2
                self.fixture.rows["selection"][0] = changed
                self.fixture.flush_rows("selection")
                with self.assertRaises(ForecastError):
                    self.fixture.reader().window_rows("selection")
        self.fixture.rows["selection"][0] = original
        self.fixture.rows["selection"].append(original.copy())
        self.fixture.flush_rows("selection")
        with self.assertRaisesRegex(ForecastError, "Duplicate"):
            self.fixture.reader().window_rows("selection")

    def test_05_numeric_channel_order_and_all_eight_model_order(self):
        reader = self.fixture.reader()
        self.assertEqual(reader.ids, IDS)
        self.assertEqual(tuple(MODELS), ("dlinear", "nlinear", "tide", "tsmixer",
                                       "itransformer", "patchtst", "nbeats", "nhits"))
        for ids in (["U1", "U10", "U2"], ["U1", "U2", "U2"]):
            with self.assertRaisesRegex(ForecastError, "numeric UID order"):
                reader.bank(ids, "selection")
        bank = reader.bank(IDS, "selection")
        batch = bank.get_batch([0], multivariate=True)
        self.assertEqual(batch["metadata"]["customer_ids"], IDS)
        self.assertEqual(batch["history"].shape, (1, 504, 3))
        self.assertEqual(batch["target"].shape, (1, 24, 3))

    def test_06_multivariate_origin_union_preserves_all_univariate_scoring_keys(self):
        bank = self.fixture.reader().bank(IDS, "selection")
        self.assertEqual(bank.n_univariate, 7)
        self.assertEqual(bank.n_multivariate, 4)
        self.assertEqual(int(np.all(bank.approved, axis=1).sum()), 0)
        recovered = []
        for batch in bank.iter_batches(2, multivariate=True):
            for b, origin in enumerate(batch["metadata"]["origins_ns"]):
                for c, uid in enumerate(batch["metadata"]["customer_ids"]):
                    if batch["metadata"]["eligible"][b, c]:
                        recovered.append((uid, int(origin)))
                        self.assertTrue(batch["target_mask"][b, :, c].all())
                    else:
                        self.assertTrue(np.all(batch["target"][b, :, c] == 0))
                        self.assertTrue(np.all(batch["target_mask"][b, :, c] == 0))
                        # Inactive targets do not erase the channel's causal history.
                        self.assertTrue(np.any(batch["history"][b, :, c] != 0))
        self.assertEqual(set(recovered), {(u, t) for u, t, _ in bank.records})
        self.assertEqual(len(recovered), bank.n_univariate)

    def test_07_counter_sampler_resumes_exactly_without_hidden_rng_state(self):
        bank = self.fixture.reader().bank(IDS, "train")
        for multi in (False, True):
            for step in (0, 5, 2000):
                original = bank.training_sample(123, step, 2, 8, multi)
                # Arbitrary earlier/later calls must not change the same-step batch.
                for other in (1, 50, 1234):
                    bank.training_sample(777, other, 3, 10, multi)
                recreated = self.fixture.reader().bank(IDS, "train")
                resumed = recreated.training_sample(123, step, 2, 8, multi)
                for field in ("history", "mask", "target", "target_mask", "origins_ns"):
                    np.testing.assert_array_equal(original[field], resumed[field])
                self.assertEqual(original["customer_ids"], resumed["customer_ids"])
        # This fixture has enough windows to detect accidental constant sampling.
        draws = [tuple(bank.training_sample(42, step, 3, 8)["origins_ns"]) for step in range(4)]
        self.assertGreater(len(set(draws)), 1)

    def test_08_inactive_channel_history_is_bound_by_multivariate_semantic_digest(self):
        original = self.fixture.reader().bank(IDS, "selection")
        # U2 is inactive Jul1; this hour is before U2's first Jul2 history begins.
        changed_hour = idx("2020-07-01") - 504
        self.assertEqual(changed_hour, idx("2020-06-10"))
        self.fixture.arrays["hourly_pretest", "U2"]["y"][changed_hour] += 7
        self.fixture.flush_array("hourly_pretest", "U2")
        changed = self.fixture.reader().bank(IDS, "selection")
        self.assertEqual(original.keys_digest, changed.keys_digest)
        self.assertEqual(original.univariate_digest, changed.univariate_digest)
        self.assertNotEqual(original.multivariate_digest, changed.multivariate_digest)
        self.assertNotEqual(original.digest, changed.digest)

    def test_09_missing_seasonal_lags_are_na_without_reducing_neural_keys(self):
        origin = idx("2020-07-01")
        arr = self.fixture.arrays["hourly_pretest", "U1"]
        for missing in (origin-24, origin-168):
            arr["released_mask"][missing] = 0
            arr["y"][missing] = 0
        self.fixture.flush_array("hourly_pretest", "U1")
        bank = self.fixture.reader().bank(IDS, "selection")
        values = bank.customer("U1")
        self.assertTrue(np.isnan(values["seasonal_24"][0, 0]))
        self.assertTrue(np.isnan(values["seasonal_168"][0, 0]))
        self.assertTrue(np.isfinite(values["y"]).all())
        self.assertEqual(bank.n_univariate, 7)
        self.assertEqual(len(values["origins_ns"]), 3)
        self.assertEqual(bank.summary["actual_participating_customers"], 3)

    def test_10_first_fixed_seven_days_use_role_calendar_not_first_seven_rows(self):
        bank = self.fixture.reader().bank(IDS, "monitor", first_days=7)
        self.assertEqual(bank.n_univariate, 6)
        self.assertEqual(list(bank.customer("U1")["origins_ns"]),
                         [timestamp_ns("2020-01-01"), timestamp_ns("2020-01-07")])
        selection = self.fixture.reader().bank(IDS, "selection", first_days=7)
        self.assertEqual(selection.n_univariate, 6)
        self.assertNotIn(timestamp_ns("2020-07-08"), selection.origins_ns)

    def test_11_unavailable_storage_and_hourly_identity_corruption_rejected(self):
        arr = self.fixture.arrays["hourly_pretest", "U1"]
        arr["released_mask"][0] = 0
        # Nonzero unavailable storage must not be silently filled/accepted.
        self.fixture.flush_array("hourly_pretest", "U1")
        with self.assertRaisesRegex(ForecastError, "neutral0"):
            self.fixture.reader().series("U1", "train")
        arr["y"][0] = 0
        arr["grid_end_exclusive"] = np.array("2020-12-31")
        self.fixture.flush_array("hourly_pretest", "U1")
        with self.assertRaisesRegex(ForecastError, "grid boundary"):
            self.fixture.reader().series("U1", "train")


class PredictionBankTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="eweld_synthetic_predictions_")
        self.addCleanup(self.temp.cleanup)
        self.fixture = SyntheticPreparation(self.temp.name)
        self.bank = self.fixture.reader().bank(IDS, "selection")
        self.directory = Path(self.temp.name) / "predictions"
        self.directory.mkdir()
        self.spec = {"fingerprint": "synthetic_job_fingerprint"}
        self.record = {
            "status": "COMPLETE", "job_fingerprint": self.spec["fingerprint"],
            "role": "selection", "input_digest": self.bank.digest,
            "ordered_ids": IDS, "files": {}, "unit": "kWh",
            "key_digest": self.bank.keys_digest,
        }
        self.payloads = {}
        for uid in IDS:
            expected = self.bank.customer(uid)
            payload = dict(origins_ns=expected["origins_ns"], y=expected["y"],
                prediction=expected["y"] + .25, customer_id=np.array(uid),
                role=np.array("selection"), unit=np.array("kWh"),
                job_fingerprint=np.array(self.spec["fingerprint"]))
            self.payloads[uid] = payload
            self.flush_payload(uid)
        self.flush_manifest()

    def flush_manifest(self):
        put_json(self.directory / "PREDICTION_BANK.json", self.record)

    def flush_payload(self, uid):
        path = self.directory / (uid + ".npz")
        payload = self.payloads[uid]
        np.savez_compressed(path, **payload)
        self.record["files"][uid] = {
            "relative_path": path.name, "sha256": digest_file(path), "bytes": path.stat().st_size,
            "origins": len(payload["origins_ns"]),
            "key_target_digest": array_hash(payload["origins_ns"].astype("<i8"), payload["y"].astype("<f8")),
            "key_digest": self.bank.prediction_key_digest(uid),
        }

    def load_u1(self):
        expected = self.bank.customer("U1")
        return load_prediction(self.directory, "U1", expected["origins_ns"], expected["y"],
                               expected_job_fingerprint=self.spec["fingerprint"])

    def test_12_exact_bank_and_prediction_load_without_model_runtime(self):
        self.assertEqual(bank_status(self.directory, self.spec, self.bank), self.record)
        np.testing.assert_array_equal(self.load_u1(), self.bank.customer("U1")["y"] + .25)

    def test_13_mutated_prediction_bytes_rejected_even_when_npz_still_parses(self):
        self.payloads["U1"]["prediction"][0, 0] += 1
        np.savez_compressed(self.directory / "U1.npz", **self.payloads["U1"])
        with self.assertRaisesRegex(ForecastError, "checksum"):
            self.load_u1()
        with self.assertRaisesRegex(ForecastError, "bytes changed"):
            bank_status(self.directory, self.spec, self.bank)

    def test_14_wrong_exact_keys_and_targets_rejected_despite_self_consistent_file_hash(self):
        self.payloads["U1"]["origins_ns"] = self.payloads["U1"]["origins_ns"] + HOUR_NS
        self.flush_payload("U1")
        self.flush_manifest()
        with self.assertRaisesRegex(ForecastError, "exact keys/targets"):
            self.load_u1()
        expected = self.bank.customer("U1")
        self.payloads["U1"]["origins_ns"] = expected["origins_ns"]
        self.payloads["U1"]["y"] = expected["y"] + .125
        self.flush_payload("U1")
        self.flush_manifest()
        with self.assertRaisesRegex(ForecastError, "exact keys/targets"):
            self.load_u1()

    def test_15_bank_rejects_wrong_job_role_input_channel_order_or_customer_support(self):
        variations = (
            ("job_fingerprint", "other_job"), ("role", "test"),
            ("input_digest", "changed_values_mask_keys"),
            ("ordered_ids", ["U1", "U10", "U2"]),
            ("files", {"U1": self.record["files"]["U1"]}),
        )
        for field, wrong in variations:
            with self.subTest(field=field):
                original = self.record[field]
                self.record[field] = wrong
                self.flush_manifest()
                with self.assertRaises(ForecastError):
                    bank_status(self.directory, self.spec, self.bank)
                self.record[field] = original

    def test_16_inner_customer_unit_fingerprint_and_nonfinite_predictions_rejected(self):
        for field, wrong in (
            ("customer_id", np.array("U2")), ("unit", np.array("kW")),
            ("job_fingerprint", np.array("other_job")),
        ):
            with self.subTest(field=field):
                original = self.payloads["U1"][field]
                self.payloads["U1"][field] = wrong
                self.flush_payload("U1")
                self.flush_manifest()
                with self.assertRaises(ForecastError):
                    self.load_u1()
                self.payloads["U1"][field] = original
        self.payloads["U1"]["prediction"][0, 0] = np.nan
        self.flush_payload("U1")
        self.flush_manifest()
        with self.assertRaisesRegex(ForecastError, "shape/values"):
            self.load_u1()


if __name__ == "__main__":
    if "torch" in sys.modules:
        raise RuntimeError("This fixture must not import or run Torch")
    unittest.main(verbosity=2)
