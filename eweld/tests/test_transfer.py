"""Dedicated EWELD Git identity, data-only restore and integrity fixtures."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from jeet_portable import transfer as t


class TransferTests(unittest.TestCase):
    def setUp(self):
        if shutil.which("git") is None:
            self.skipTest("Local Git is required; these fixtures never contact a remote.")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source, self.bundle = self.base / "source", self.base / "bundle"
        self.put(self.source, ".gitignore", b".local/\neweld/inputs/\neweld/results/\neweld/cache/\neweld/.venv_paper310/\nvea/\n**/__pycache__/\n")
        self.put(self.source, ".gitattributes", b"* text=auto eol=lf\n")
        self.put(self.source, "tools/JEET.ps1", b"# fixture\n")
        self.put(self.source, "eweld/code/jeet_portable/core.py", b"print('model')\n")
        self.put(self.source, "eweld/configs/PLAN.json", b'{}\n')
        self.put(self.source, "eweld/environment/requirements.txt", b"# fixture\n")
        self.put(self.source, "eweld/docs/directives/instruction.txt", b"EWELD only\n")
        self.git(self.source, "init")
        self.git(self.source, "config", "user.name", "Fixture")
        self.git(self.source, "config", "user.email", "fixture@example.invalid")
        self.git(self.source, "config", "core.autocrlf", "false")
        self.git(self.source, "remote", "add", "origin", t.EXPECTED_REMOTE)
        self.git(self.source, "config", "jeet.expectedRemote", t.EXPECTED_REMOTE)
        self.git(self.source, "add", ".")
        self.git(self.source, "commit", "-m", "fixture source")
        self.source_count = 7
        self.raw_path = "eweld/inputs/EWELD/Electricity Consumption/A/U1.csv"
        self.put(self.source, self.raw_path, b"date,kwh\n2020-01-01,1\n")
        self.put(self.source, "eweld/inputs/EWELD.zip", b"raw archive fixture")
        self.put(self.source, "eweld/results/reports/check.json", b'{"status":"PASS"}\n')
        self.put(self.source, "eweld/cache/preparation/cache.parquet", b"fixture cache")

    def put(self, root, relative, value):
        path = root.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        return path

    def git(self, root, *args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def snapshot(self, root):
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def target_clone(self, name="target"):
        target = self.base / name
        result = subprocess.run(["git", "clone", "--no-local", str(self.source), str(target)], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.git(target, "remote", "set-url", "origin", t.EXPECTED_REMOTE)
        self.git(target, "config", "core.autocrlf", "false")
        self.git(target, "config", "user.name", "Fixture")
        self.git(target, "config", "user.email", "fixture@example.invalid")
        return target

    def read_manifest(self):
        return json.loads((self.bundle / t.MANIFEST_NAME).read_text())

    def edit_manifest(self, mutate):
        value = self.read_manifest()
        mutate(value)
        (self.bundle / t.MANIFEST_NAME).write_text(json.dumps(value), encoding="utf-8")

    def assert_restore_no_writes(self, target):
        before = self.snapshot(target)
        with self.assertRaises(t.TransferError):
            t.restore(self.bundle, target)
        self.assertEqual(before, self.snapshot(target))

    def test_roundtrip_data_only_source_directives_and_environment_exclusion(self):
        self.put(self.source, "eweld/.venv_paper310/Scripts/python.exe", b"excluded")
        self.put(self.source, ".local/machine.json", b"excluded machine config")
        self.put(self.source, "vea/inputs/raw.csv", b"unrelated")
        self.put(self.source, "eweld/inputs/envs/secret.txt", b"excluded")
        old = self.base / "old_jeet"
        self.put(old, "vea/.venv/Scripts/python.exe", b"old environment")
        old_before = self.snapshot(old)
        self.put(self.source, ".local/WORK.lock", b"0")
        before = self.snapshot(self.source)
        report = t.pack(self.source, self.bundle)
        self.assertEqual(report["status"], "PACKED_VERIFIED")
        self.assertEqual(report["file_count"], self.source_count + 3)
        self.assertEqual(before, self.snapshot(self.source))
        self.assertEqual(t.verify(self.bundle)["dataset"], "EWELD")
        self.assertFalse((self.bundle / "payload/eweld/cache").exists())
        self.assertFalse((self.bundle / "payload/eweld/.venv_paper310").exists())
        self.assertFalse((self.bundle / "payload/.local").exists())
        self.assertFalse((self.bundle / "payload/vea").exists())
        self.assertTrue((self.bundle / "payload/eweld/docs/directives/instruction.txt").exists())
        target = self.target_clone()
        self.put(target, "vea/keep.txt", b"VEA must survive")
        git_before = self.snapshot(target / ".git")
        code_before = self.snapshot(target / "eweld/code")
        restored = t.restore(self.bundle, target)
        self.assertEqual(restored["copied_files"], 3)
        self.assertEqual(restored["verified_source_files"], self.source_count)
        self.assertEqual(git_before, self.snapshot(target / ".git"))
        self.assertEqual(code_before, self.snapshot(target / "eweld/code"))
        self.assertEqual((target / "vea/keep.txt").read_bytes(), b"VEA must survive")
        again = t.restore(self.bundle, target)
        self.assertEqual((again["copied_files"], again["reused_files"]), (0, 3))
        self.assertEqual(old_before, self.snapshot(old))

    def test_include_cache_and_repeat_identical_bundle(self):
        first = t.pack(self.source, self.bundle, include_prepared=True)
        self.assertEqual(first["file_count"], self.source_count + 4)
        second = t.pack(self.source, self.bundle, include_prepared=True)
        self.assertEqual(second["status"], "ALREADY_COMPLETE")
        self.assertEqual(first["manifest_sha256"], second["manifest_sha256"])
        with self.assertRaises(t.TransferError):
            t.pack(self.source, self.bundle)
        stale = self.put(self.bundle, ".jeet-transfer-" + "c" * 32 + ".tmp", b"stale")
        self.assertEqual(t.pack(self.source, self.bundle, True)["status"], "ALREADY_COMPLETE")
        self.assertFalse(stale.exists())

    def test_mutable_latest_and_current_pointers_stay_local(self):
        latest = "eweld/results/latest/verify-transfer.json"
        pointer = "eweld/results/CURRENT_PREPARATION.json"
        cache_pointer = "eweld/cache/CURRENT_PREPARATION.json"
        for path in (latest, pointer, cache_pointer):
            self.put(self.source, path, b"home pointer")
        t.pack(self.source, self.bundle, True)
        target = self.target_clone()
        for path in (latest, pointer, cache_pointer):
            self.assertFalse((self.bundle / "payload" / path).exists())
            self.put(target, path, b"office pointer")
        t.restore(self.bundle, target)
        for path in (latest, pointer, cache_pointer):
            self.assertEqual((target / path).read_bytes(), b"office pointer")
        self.assertTrue((target / "eweld/cache/preparation/cache.parquet").exists())

    def test_wrong_source_remote_expected_remote_dirty_head_and_wrong_top_rejected(self):
        for key in ("remote.origin.url", "jeet.expectedRemote"):
            self.git(self.source, "config", key, "https://github.com/cute0prog/jeet.git")
            with self.assertRaises(t.TransferError):
                t.pack(self.source, self.bundle)
            self.assertFalse(self.bundle.exists())
            self.git(self.source, "config", key, t.EXPECTED_REMOTE)
        self.put(self.source, "eweld/code/jeet_portable/core.py", b"changed source\n")
        with self.assertRaises(t.TransferError):
            t.pack(self.source, self.bundle)
        self.git(self.source, "restore", "eweld/code/jeet_portable/core.py")
        with self.assertRaises(t.TransferError):
            t.pack(self.source / "eweld", self.bundle)
        self.put(self.source, "inputs/EWELD.zip", b"not adopted")
        with self.assertRaises(t.TransferError):
            t.pack(self.source, self.bundle)
        self.assertFalse(self.bundle.exists())

    def test_wrong_target_remote_expected_remote_head_and_dirty_worktree_before_writes(self):
        t.pack(self.source, self.bundle)
        for key in ("remote.origin.url", "jeet.expectedRemote"):
            target = self.target_clone(key.replace(".", "_"))
            self.git(target, "config", key, "https://github.com/cute0prog/jeet.git")
            self.assert_restore_no_writes(target)
        target = self.target_clone("wrong_head")
        self.git(target, "commit", "--allow-empty", "-m", "different HEAD same files")
        self.assert_restore_no_writes(target)
        target = self.target_clone("dirty")
        self.put(target, "eweld/code/jeet_portable/core.py", b"local user edit\n")
        self.assert_restore_no_writes(target)
        target = self.target_clone("assume_unchanged")
        self.git(target, "update-index", "--assume-unchanged", "eweld/code/jeet_portable/core.py")
        self.assert_restore_no_writes(target)

    def test_wrong_dataset_bundle_and_source_hash_before_writes(self):
        t.pack(self.source, self.bundle)
        target = self.target_clone()
        original = (self.bundle / t.MANIFEST_NAME).read_bytes()
        for mutate in (lambda m: m.update(dataset="VEA"), lambda m: m.update(project="jeet"),
                       lambda m: m.update(schema="JEET_VEA_TRANSFER_V1"),
                       lambda m: m["source_git"].update(origin="https://github.com/cute0prog/jeet.git")):
            (self.bundle / t.MANIFEST_NAME).write_bytes(original)
            self.edit_manifest(mutate)
            self.assert_restore_no_writes(target)
        (self.bundle / t.MANIFEST_NAME).write_bytes(original)
        payload = self.bundle / "payload/eweld/code/jeet_portable/core.py"
        payload.write_bytes(b"changed bundled code\n")
        record = t._file_record(payload, "eweld/code/jeet_portable/core.py")
        def change_record(m):
            for i, row in enumerate(m["files"]):
                if row["path"] == record["path"]:
                    m["files"][i] = record
            m["total_bytes"] = sum(row["bytes"] for row in m["files"])
        self.edit_manifest(change_record)
        self.assertEqual(t.verify(self.bundle)["status"], "VERIFIED")
        self.assert_restore_no_writes(target)

    def test_overlap_and_nonclone_refused_without_creation(self):
        for dest in (self.source / "eweld/results/transfer", self.base):
            with self.assertRaises(t.TransferError):
                t.pack(self.source, dest)
        t.pack(self.source, self.bundle)
        target = self.base / "not-a-clone"
        with self.assertRaises(t.TransferError):
            t.restore(self.bundle, target)
        self.assertFalse(target.exists())

    def test_conflict_preflight_preserves_entire_target(self):
        t.pack(self.source, self.bundle)
        target = self.target_clone()
        conflict = self.put(target, "eweld/results/reports/check.json", b"keep existing")
        self.assert_restore_no_writes(target)
        self.assertEqual(conflict.read_bytes(), b"keep existing")
        self.assertFalse((target / self.raw_path).exists())
        self.assertFalse((target / ".local").exists())

    def test_partial_exact_hash_resume_and_conflicting_partial_preserved(self):
        relative = "eweld/code/jeet_portable/core.py"
        partial = self.put(self.bundle / "payload", relative, b"conflict")
        temp = self.put(self.bundle, ".jeet-transfer-" + "a" * 32 + ".tmp", b"temporary")
        payload_temp = self.put(self.bundle / "payload", "eweld/code/jeet_portable/.jeet-transfer-" + "b" * 32 + ".tmp", b"temporary")
        with self.assertRaises(t.TransferError):
            t.pack(self.source, self.bundle)
        self.assertTrue(temp.exists())
        self.assertTrue(payload_temp.exists())
        partial.write_bytes((self.source / relative).read_bytes())
        report = t.pack(self.source, self.bundle)
        self.assertEqual(report["reused_files"], 1)
        self.assertEqual(report["copied_files"], self.source_count + 2)
        self.assertFalse(temp.exists())
        self.assertFalse(payload_temp.exists())

    def test_unlisted_payload_and_empty_vea_directory_rejected(self):
        t.pack(self.source, self.bundle)
        extra = self.put(self.bundle / "payload", "eweld/code/unlisted.py", b"extra")
        with self.assertRaises(t.TransferError):
            t.verify(self.bundle)
        extra.unlink()
        (self.bundle / "payload/vea").mkdir()
        with self.assertRaises(t.TransferError):
            t.verify(self.bundle)

    def test_malformed_paths_duplicate_cases_and_counts_rejected(self):
        t.pack(self.source, self.bundle)
        original = (self.bundle / t.MANIFEST_NAME).read_bytes()
        for path in ("../outside", "C:/outside", "eweld/code/../escape.py", "eweld/code/a:stream.py",
                     "eweld/code/CON.txt", "eweld/code/back\\slash.py", "eweld/code/trailing. ",
                     "vea/inputs/raw.csv", "eweld/.venv_paper310/python.exe", ".git/config",
                     "eweld/results/latest/a.json", "eweld/cache/CURRENT_PREPARATION.json"):
            with self.subTest(path=path):
                (self.bundle / t.MANIFEST_NAME).write_bytes(original)
                self.edit_manifest(lambda m: m["files"][0].update(path=path))
                with self.assertRaises(t.TransferError):
                    t.verify(self.bundle)
        for mutate in (lambda m: m.update(total_bytes=-1), lambda m: m["files"][0].update(bytes=True),
                       lambda m: m.update(include_prepared="false"), lambda m: m["source_git"].update(head="wrong")):
            (self.bundle / t.MANIFEST_NAME).write_bytes(original)
            self.edit_manifest(mutate)
            with self.assertRaises(t.TransferError):
                t.verify(self.bundle)

    def test_case_collision_symlinks_and_tracked_raw_rejected(self):
        self.put(self.source, "eweld/inputs/Case/one.csv", b"one")
        other = self.put(self.source, "eweld/inputs/case/two.csv", b"two")
        if not (other.parent / "one.csv").exists():
            with self.assertRaises(t.TransferError):
                t.pack(self.source, self.bundle)
        shutil.rmtree(self.source / "eweld/inputs/Case")
        if (self.source / "eweld/inputs/case").exists():
            shutil.rmtree(self.source / "eweld/inputs/case")
        self.git(self.source, "add", "-f", self.raw_path)
        self.git(self.source, "commit", "-m", "bad tracked raw fixture")
        with self.assertRaises(t.TransferError):
            t.pack(self.source, self.bundle)

    def test_symlink_source_and_target_parent_rejected(self):
        external = self.base / "outside.csv"
        external.write_bytes(b"outside")
        link = self.source / "eweld/inputs/link.csv"
        try:
            link.symlink_to(external)
        except OSError:
            self.skipTest("Symlink creation is unavailable on this host.")
        with self.assertRaises(t.TransferError):
            t.pack(self.source, self.bundle)
        link.unlink()
        t.pack(self.source, self.bundle)
        target = self.target_clone()
        outside = self.base / "outside-dir"
        outside.mkdir()
        (target / "eweld/inputs").symlink_to(outside, target_is_directory=True)
        self.assert_restore_no_writes(target)
        self.assertEqual(list(outside.iterdir()), [])

    def test_workspace_lock_and_disk_budget_fail_before_bundle_creation(self):
        with t._FileLock(self.source / ".local/WORK.lock", create=True):
            with self.assertRaises(t.TransferError):
                t.pack(self.source, self.bundle)
        self.assertFalse(self.bundle.exists())
        usage = shutil.disk_usage(self.base)
        with mock.patch.object(t.shutil, "disk_usage", return_value=type(usage)(100, 99, 1)):
            with self.assertRaises(t.TransferError):
                t.pack(self.source, self.bundle)
        self.assertFalse(self.bundle.exists())

    def test_transient_sharing_retry_and_bounded_denial(self):
        relative = "eweld/code/jeet_portable/core.py"
        row = t._file_record(self.source / relative, relative)
        publish = t._publish_new
        calls = []
        def denied_once(temp, target):
            calls.append(target)
            if len(calls) == 1:
                raise PermissionError(errno.EACCES, "sharing denied")
            return publish(temp, target)
        with mock.patch.object(t, "_publish_new", side_effect=denied_once), mock.patch.object(t.time, "sleep"):
            t._copy_new(self.source / relative, self.bundle / "payload", row)
        self.assertEqual(len(calls), 2)
        self.assertEqual(list(self.bundle.rglob(".jeet-transfer-*.tmp")), [])
        shutil.rmtree(self.bundle)
        with mock.patch.object(t, "_publish_new", side_effect=PermissionError(errno.EACCES, "busy")), mock.patch.object(t.time, "sleep") as pause:
            with self.assertRaises(PermissionError):
                t.pack(self.source, self.bundle)
        self.assertEqual(pause.call_count, len(t.RETRY_DELAYS))
        self.assertFalse((self.bundle / t.MANIFEST_NAME).exists())
        self.assertEqual(list(self.bundle.rglob(".jeet-transfer-*.tmp")), [])

    def test_common_workspace_lock_and_transfer_share_the_same_os_lock(self):
        from jeet_portable import common
        with common.workspace_lock(self.source, "fixture-preparation"):
            with self.assertRaises(t.TransferError):
                t.pack(self.source, self.bundle)
        self.assertFalse(self.bundle.exists())
        with t._FileLock(self.source / ".local/WORK.lock", create=True):
            with self.assertRaises(common.PortableError):
                with common.workspace_lock(self.source, "fixture-import"):
                    self.fail("The same workspace lock must not be acquired twice.")
        self.assertEqual(t.pack(self.source, self.bundle)["status"], "PACKED_VERIFIED")

    def test_git_identity_change_during_copy_leaves_unsealed_bundle(self):
        copy = t._copy_new
        called = False
        def change_head(source, base, row):
            nonlocal called
            result = copy(source, base, row)
            if not called:
                self.git(self.source, "commit", "--allow-empty", "-m", "concurrent commit")
                called = True
            return result
        with mock.patch.object(t, "_copy_new", side_effect=change_head):
            with self.assertRaises(t.TransferError):
                t.pack(self.source, self.bundle)
        self.assertFalse((self.bundle / t.MANIFEST_NAME).exists())


if __name__ == "__main__":
    unittest.main()
