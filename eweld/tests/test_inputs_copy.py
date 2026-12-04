"""Raw-only EWELD copy fixtures: preservation, resume and preflight conflicts."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from jeet_portable import inputs_copy as ic
from jeet_portable import transfer as t


class InputCopyTests(unittest.TestCase):
    def setUp(self):
        if shutil.which("git") is None:
            self.skipTest("Local Git is required; no remote network is used.")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "old_jeet/eweld/inputs"
        self.root = self.base / "jeet_eweld"
        self.put(self.source, "EWELD/Electricity Consumption/C/U1.csv", b"date,kWh\n2020-01-01,1\n")
        self.put(self.source, "EWELD/Weather Data/weather.csv", b"date,temp\n2020-01-01,4\n")
        self.put(self.source, "EWELD.zip", b"archive fixture")
        self.put(self.base / "old_jeet", "vea/results/keep.json", b"prior VEA")
        self.put(self.root, ".gitignore", b".local/\neweld/inputs/\neweld/results/\neweld/cache/\neweld/.venv_paper310/\nvea/\n")
        self.put(self.root, "eweld/code/main.py", b"print('scaffold')\n")
        self.put(self.root, ".local/machine.json", b"EWELD current machine")
        self.put(self.root, "eweld/.venv_paper310/keep.txt", b"current EWELD environment")
        self.put(self.root, "vea/keep.txt", b"VEA files untouched")
        self.git("init")
        self.git("remote", "add", "origin", t.EXPECTED_REMOTE)
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.invalid")

    def put(self, root, relative, value):
        path = root.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        return path

    def git(self, *args):
        result = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def snapshot(self, root):
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def test_initial_uncommitted_repository_copy_hash_report_resume_and_old_root_unchanged(self):
        (self.root / "eweld/inputs").mkdir()
        old_before = self.snapshot(self.base / "old_jeet")
        source_before = self.snapshot(self.source)
        target_before = self.snapshot(self.root)
        first = ic.copy_inputs(self.source, self.root)
        self.assertEqual(first["status"], "INPUTS_COPIED_VERIFIED")
        self.assertEqual((first["copied_files"], first["reused_files"], first["file_count"]), (3, 0, 3))
        self.assertEqual(first["total_bytes"], sum(map(len, source_before.values())))
        self.assertTrue(first["source_preserved"])
        self.assertIsNone(first["repository"]["head"])
        for row in first["files"]:
            self.assertTrue(row["path"].startswith("eweld/inputs/"))
            content = (self.root / row["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), row["sha256"])
            self.assertEqual(len(content), row["bytes"])
        second = ic.copy_inputs(self.source, self.root)
        self.assertEqual((second["copied_files"], second["reused_files"]), (0, 3))
        self.assertEqual(first["files"], second["files"])
        self.assertEqual(old_before, self.snapshot(self.base / "old_jeet"))
        after = self.snapshot(self.root)
        self.assertEqual(target_before, {key: value for key, value in after.items() if not key.startswith("eweld/inputs/")})

    def test_partial_identical_files_resume_and_stale_own_temp_removed(self):
        relative = "EWELD.zip"
        self.put(self.root / "eweld/inputs", relative, (self.source / relative).read_bytes())
        temp = self.put(self.root / "eweld/inputs", ".jeet-transfer-" + "a" * 32 + ".tmp", b"partial")
        report = ic.copy_inputs(self.source, self.root)
        self.assertEqual((report["copied_files"], report["reused_files"]), (2, 1))
        self.assertFalse(temp.exists())

    def test_different_or_unplanned_target_fails_before_any_copy(self):
        conflict = self.put(self.root / "eweld/inputs", "EWELD/Weather Data/weather.csv", b"do not replace")
        before = self.snapshot(self.root)
        with self.assertRaises(t.TransferError):
            ic.copy_inputs(self.source, self.root)
        self.assertEqual(before, self.snapshot(self.root))
        conflict.unlink()
        self.put(self.root / "eweld/inputs", "unplanned.csv", b"keep extra raw")
        before = self.snapshot(self.root)
        with self.assertRaises(t.TransferError):
            ic.copy_inputs(self.source, self.root)
        self.assertEqual(before, self.snapshot(self.root))
        self.assertFalse((self.root / "eweld/inputs/EWELD.zip").exists())

    def test_wrong_repository_and_nonrepository_fail_without_copy(self):
        self.git("remote", "set-url", "origin", "https://github.com/cute0prog/jeet.git")
        before = self.snapshot(self.root)
        with self.assertRaises(t.TransferError):
            ic.copy_inputs(self.source, self.root)
        self.assertEqual(before, self.snapshot(self.root))
        other = self.base / "not-repository"
        with self.assertRaises(t.TransferError):
            ic.copy_inputs(self.source, other)
        self.assertFalse(other.exists())

    def test_source_root_overlap_empty_and_wrong_source_rejected(self):
        for source in (self.root, self.root / "eweld/inputs", self.base):
            with self.assertRaises(t.TransferError):
                ic.copy_inputs(source, self.root)
        empty = self.base / "empty"
        empty.mkdir()
        with self.assertRaises(t.TransferError):
            ic.copy_inputs(empty, self.root)
        (empty / "EWELD/Electricity Consumption").mkdir(parents=True)
        with self.assertRaises(t.TransferError):
            ic.copy_inputs(empty, self.root)
        self.assertFalse((self.root / "eweld/inputs").exists())

    def test_accidental_repository_or_environment_inside_inputs_rejected(self):
        for relative in (".git/config", "vea/raw.csv", "code/main.py", "eweld/.venv_paper310/python.exe"):
            added = self.put(self.source, relative, b"unrelated")
            before = self.snapshot(self.root)
            with self.assertRaises(t.TransferError):
                ic.copy_inputs(self.source, self.root)
            self.assertEqual(before, self.snapshot(self.root))
            # Remove just the fixture subtree created by this iteration.
            shutil.rmtree(self.source / relative.split("/")[0])

    def test_symlink_and_case_collision_fail_without_copy(self):
        outside = self.base / "outside.csv"
        outside.write_bytes(b"unrelated")
        link = self.source / "link.csv"
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest("Symlinks unavailable on this host.")
        with self.assertRaises(t.TransferError):
            ic.copy_inputs(self.source, self.root)
        link.unlink()
        self.put(self.source, "Case/one.csv", b"one")
        other = self.put(self.source, "case/two.csv", b"two")
        if not (other.parent / "one.csv").exists():
            with self.assertRaises(t.TransferError):
                ic.copy_inputs(self.source, self.root)
        self.assertFalse((self.root / "eweld/inputs").exists())

    def test_disk_budget_failure_before_any_target_change(self):
        before = self.snapshot(self.root)
        usage = shutil.disk_usage(self.base)
        with mock.patch.object(t.shutil, "disk_usage", return_value=type(usage)(100, 99, 1)):
            with self.assertRaises(t.TransferError):
                ic.copy_inputs(self.source, self.root)
        self.assertEqual(before, self.snapshot(self.root))

    def test_source_mutation_during_copy_is_not_accepted(self):
        copy = t._copy_new
        changed = False
        def mutate(source, base, row):
            nonlocal changed
            result = copy(source, base, row)
            if not changed:
                source.write_bytes(b"changed during copy")
                changed = True
            return result
        with mock.patch.object(t, "_copy_new", side_effect=mutate):
            with self.assertRaises(t.TransferError):
                ic.copy_inputs(self.source, self.root)


if __name__ == "__main__":
    unittest.main()
