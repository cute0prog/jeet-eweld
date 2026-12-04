"""Small fixtures for raw byte integrity, portable names and status gates.

These tests never fit a model and never run the full EWELD ETL.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings
import zipfile

from jeet_portable import raw
from jeet_portable.common import PortableError


CSV = b"Time,Value\r\n2018-01-01 00:00:00,1.25\r\n2018-01-01 00:15:00,0\r\n"
CSV2 = b"\xef\xbb\xbfTime,Value,Published\n2018-01-01 00:00:00,2.5,yes\n"


class RawPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.root = self.base / "home"
        self.root.mkdir()
        self.addCleanup(self.temporary.cleanup)

    def put(self, relative, content=CSV, root=None):
        path = (root or self.root) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def folder_member(self, name="U1", division="C10 Food", content=CSV, root=None):
        return self.put(f"eweld/inputs/EWELD/Electricity Consumption/C/{division}/{name}.csv",
                        content, root=root)

    def make_zip(self, members, relative="eweld/inputs/EWELD.zip"):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in members:
                archive.writestr(name, content)
        return path

    def test_directory_normalization_preserves_bytes_and_is_root_independent(self):
        first = self.folder_member()
        second = self.folder_member("U2", "C20 Chemicals", CSV2)
        note = self.put("eweld/inputs/EWELD/Electricity Consumption/C/notes.txt", b"not a customer")
        original = {p: p.read_bytes() for p in (first, second, note)}
        observed = raw.inventory(self.root)
        self.assertEqual(observed["status"], "INVENTORY_READY")
        self.assertEqual(observed["selected_customer_count"], 2)
        self.assertEqual(len(observed["expanded_C_regular_file_inventory"]), 3)
        archive_path, report = raw._normalize_archive(self.root, observed)
        creation_manifest = self.root / report["normalized_manifest_relative_path"]
        creation_bytes = creation_manifest.read_bytes()
        with zipfile.ZipFile(archive_path) as archive:
            self.assertEqual(archive.namelist(), ["C/C10 Food/U1.csv", "C/C20 Chemicals/U2.csv"])
            self.assertEqual(archive.read("C/C10 Food/U1.csv"), CSV)
            self.assertEqual(archive.read("C/C20 Chemicals/U2.csv"), CSV2)
            for info in archive.infolist():
                self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
                self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
        repeated_path, repeated = raw._normalize_archive(self.root, observed)
        self.assertEqual(repeated_path, archive_path)
        self.assertTrue(repeated["archive_reused_exact_bytes"])
        self.assertEqual(creation_manifest.read_bytes(), creation_bytes)
        self.assertEqual(report["normalized_archive_sha256"], repeated["normalized_archive_sha256"])
        other = self.base / "office"
        other.mkdir()
        self.folder_member(root=other)
        self.folder_member("U2", "C20 Chemicals", CSV2, root=other)
        moved = raw.inventory(other)
        other_archive, _ = raw._normalize_archive(other, moved)
        self.assertEqual(observed["raw_content_fingerprint"], moved["raw_content_fingerprint"])
        self.assertEqual(archive_path.read_bytes(), other_archive.read_bytes())
        self.assertEqual(original, {p: p.read_bytes() for p in original})

    def test_whole_archive_hash_and_prefix_mapping(self):
        original = self.make_zip([
            ("EWELD/Electricity Consumption/C/C10 Food/U1.csv", CSV),
            ("EWELD/Electricity Consumption/A/A01/U90.csv", CSV2),
        ])
        before = original.read_bytes()
        observed = raw.inventory(self.root)
        self.assertEqual(observed["source"]["kind"], "zip")
        self.assertEqual(observed["source"]["sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(observed["selected_customer_count"], 1)
        normalized, _ = raw._normalize_archive(self.root, observed)
        with zipfile.ZipFile(normalized) as archive:
            self.assertEqual(archive.namelist(), ["C/C10 Food/U1.csv"])
            self.assertEqual(archive.read(archive.namelist()[0]), CSV)
        self.assertEqual(original.read_bytes(), before)

    def test_expanded_source_is_preferred_and_original_zip_hashed(self):
        self.folder_member()
        archive = self.make_zip([("C/C20/U2.csv", CSV2)])
        observed = raw.inventory(self.root)
        self.assertEqual(observed["source"]["kind"], "directory")
        self.assertEqual([x["unique_id"] for x in observed["members"]], ["U1"])
        self.assertEqual(observed["archives_seen"][0]["sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())

    def test_duplicate_customer_across_divisions_is_rejected(self):
        self.folder_member("U1", "C10")
        self.folder_member("U1", "C20")
        with self.assertRaisesRegex(raw.RawError, "Duplicate manufacturing customer"):
            raw.inventory(self.root)

    def test_duplicate_archive_name_is_rejected(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.make_zip([("C/C10/U1.csv", CSV), ("C/C10/U1.csv", CSV2)])
        with self.assertRaisesRegex(raw.RawError, "Duplicate/case-colliding"):
            raw.inventory(self.root)

    def test_archive_path_traversal_and_absolute_names_are_rejected(self):
        for bad in ("../C/C10/U1.csv", "C/C10/../../U1.csv", "/C/C10/U1.csv",
                    "C:\\C10\\U1.csv", "C/C10//U1.csv"):
            with self.subTest(name=bad):
                self.make_zip([(bad, CSV)])
                with self.assertRaises(raw.RawError):
                    raw.inventory(self.root)

    def test_archive_symlink_is_rejected(self):
        path = self.make_zip([])
        info = zipfile.ZipInfo("C/C10/U1.csv")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(info, b"../../outside.csv")
        with self.assertRaisesRegex(raw.RawError, "symlink/special"):
            raw.inventory(self.root)

    def test_implicit_archive_directory_case_collision_is_rejected(self):
        self.make_zip([("C/Chemicals/U1.csv", CSV), ("C/chemicals/U2.csv", CSV2)])
        with self.assertRaisesRegex(raw.RawError, "Case-colliding ZIP directory"):
            raw.inventory(self.root)

    def test_directory_symlink_is_rejected(self):
        target = self.put("other.csv", CSV)
        place = self.root / "eweld/inputs/C/C10/U1.csv"
        place.parent.mkdir(parents=True)
        try:
            place.symlink_to(target)
        except (NotImplementedError, OSError):
            self.skipTest("This platform does not permit unprivileged symlink creation.")
        with self.assertRaises(PortableError):
            raw.inventory(self.root)

    def test_ambiguous_source_roots_and_archive_prefixes_are_rejected(self):
        self.folder_member()
        extra = self.put("eweld/inputs/C/C10/U2.csv", CSV2)
        with self.assertRaisesRegex(raw.RawError, "Multiple expanded C roots"):
            raw.inventory(self.root)
        extra.unlink()
        extra.parent.rmdir()
        extra.parent.parent.rmdir()
        self.folder_member().unlink()
        # Remove the now-empty expanded tree: discovery must not silently prefer it.
        for path in reversed(list((self.root / "eweld/inputs/EWELD").rglob("*"))):
            if path.is_dir():
                path.rmdir()
        (self.root / "eweld/inputs/EWELD").rmdir()
        self.make_zip([("C/C10/U1.csv", CSV),
                       ("EWELD/Electricity Consumption/C/C20/U2.csv", CSV2)])
        with self.assertRaisesRegex(raw.RawError, "multiple supported manufacturing roots"):
            raw.inventory(self.root)

    def test_missing_schema_or_noncanonical_customer_rejected(self):
        path = self.folder_member(content=b"timestamp,kwh\n2018-01-01,1\n")
        with self.assertRaisesRegex(raw.RawError, "Time and Value"):
            raw.inventory(self.root)
        path.unlink()
        self.folder_member("U01")
        with self.assertRaisesRegex(raw.RawError, "noncanonical"):
            raw.inventory(self.root)

    def test_changed_source_is_not_published_under_old_identity(self):
        path = self.folder_member()
        observed = raw.inventory(self.root)
        path.write_bytes(CSV2)
        with self.assertRaisesRegex(raw.RawError, "changed after inventory"):
            raw._normalize_archive(self.root, observed)
        self.assertEqual(list((self.root / "eweld/cache/input_archive").glob("*.zip")), [])

    def test_existing_normalized_archive_corruption_is_not_silently_reused(self):
        self.folder_member()
        observed = raw.inventory(self.root)
        target, _ = raw._normalize_archive(self.root, observed)
        target.write_bytes(b"corrupt evidence retained")
        with self.assertRaisesRegex(raw.RawError, "Existing normalized archive differs"):
            raw._normalize_archive(self.root, observed)
        self.assertEqual(target.read_bytes(), b"corrupt evidence retained")

    def fake_backends(self, *, mismatches=None, partition_status="READY"):
        prep_file = self.put("fake_backend/preparation.py", b"# fixture preparation\n")
        partition_file = self.put("fake_backend/partitions.py", b"# fixture partitions\n")
        original_json = lambda *args, **kwargs: None
        original_csv = lambda *args, **kwargs: None
        original_npz = lambda *args, **kwargs: None
        prepared = {"status": "COMPLETE", "preparation_fingerprint": "fixture-prep",
                    "cohort_fingerprint": "fixture-cohort", "b1_mismatches": mismatches or [],
                    "actual": {"manufacturing_csv_count": 1}}
        partition = {"status": partition_status, "partition_fingerprint": "fixture-partition",
                     "selected_k": 3 if partition_status == "READY" else None,
                     "cluster_sizes": {"0": 66, "1": 48, "2": 42} if partition_status == "READY" else {}}
        first = SimpleNamespace(__file__=str(prep_file), atomic_json=original_json,
                                atomic_csv=original_csv, atomic_npz=original_npz,
                                prepare_data=mock.Mock(return_value=prepared))
        second = SimpleNamespace(__file__=str(partition_file), atomic_json=original_json,
                                 atomic_csv=original_csv,
                                 prepare_partitions=mock.Mock(return_value=partition))
        return first, second

    def test_prepare_calls_original_semantics_and_marks_data_review(self):
        self.folder_member()
        first, second = self.fake_backends(mismatches=["manufacturing_csv_count"])
        original_atomic = first.atomic_json
        with mock.patch.object(raw, "_load_backend", return_value=(first, second)), \
                mock.patch.object(raw, "_runtime_versions", return_value={"numpy": "fixture"}):
            result = raw.prepare(self.root)
        self.assertEqual(result["status"], "DATA_REVIEW_REQUIRED")
        self.assertFalse(result["data_and_structure_ready"])
        self.assertFalse(result["all_model_end_to_end_validated"])
        self.assertIs(first.atomic_json, original_atomic)
        kwargs = first.prepare_data.call_args.kwargs
        self.assertEqual(set(kwargs["protocol"]), {"data"})
        self.assertEqual(set(kwargs["protocol"]["data"]), {"expected_zip_sha256", "expected_zip_bytes"})
        self.assertEqual(kwargs["protocol"]["data"]["expected_zip_sha256"], result["normalized_archive_sha256"])
        self.assertNotIn("protocol", second.prepare_partitions.call_args.kwargs)
        pointer = json.loads((self.root / ".local/CURRENT_PREPARATION.json").read_text())
        self.assertEqual(pointer, result)
        self.assertFalse(Path(pointer["preparation_relative_path"]).is_absolute())
        self.assertTrue(pointer["protocol_scope"]["reads_2021_raw_during_preparation"])
        self.assertFalse(pointer["protocol_scope"]["test_error_calculated"])

    def test_partition_block_preserves_data_mismatches_without_forcing_k3(self):
        self.folder_member()
        first, second = self.fake_backends(mismatches=["w168_cohort_count"], partition_status="STRUCTURE_BLOCKED")
        with mock.patch.object(raw, "_load_backend", return_value=(first, second)), \
                mock.patch.object(raw, "_runtime_versions", return_value={}):
            result = raw.prepare(self.root)
        self.assertEqual(result["status"], "STRUCTURE_BLOCKED")
        self.assertEqual(result["b1_mismatches"], ["w168_cohort_count"])
        self.assertIsNone(result["selected_k"])

    def test_atomic_bindings_restored_after_backend_exception(self):
        first, second = self.fake_backends()
        original = first.atomic_csv
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with raw._atomic_backend(first, second):
                self.assertIs(first.atomic_csv, raw.atomic_csv)
                raise RuntimeError("fixture failure")
        self.assertIs(first.atomic_csv, original)


if __name__ == "__main__":
    unittest.main()
