"""Focused separation boundaries; temporary repositories and no scientific fits.

The POSIX GPU-lock fixture is not evidence of Windows mutex execution.
No user's repository, VEA environment, raw data, or remote is written.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from jeet_portable import common


@unittest.skipUnless(shutil.which("git"), "Git is required for local repository fixtures")
class RepositoryIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eweld-v2-git-fixture-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "jeet_eweld"
        self.root.mkdir()
        self.git("init")
        self.git("remote", "add", "origin", common.EXPECTED_REMOTE)
        self.git("config", "--local", "jeet.expectedRemote", common.EXPECTED_REMOTE)

    def git(self, *arguments):
        return subprocess.run(
            ["git", "-C", str(self.root), *arguments], check=True,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )

    def test_new_repository_root_is_accepted_without_remote_network(self):
        report = common.assert_repository(self.root)
        self.assertEqual(report["dataset"], "EWELD")
        self.assertEqual(Path(report["repository_root"]), self.root)
        self.assertTrue(report["origin_verified"])
        self.assertFalse((self.root / ".local").exists())

    def test_nested_code_directory_cannot_be_repository_root(self):
        nested = self.root / "eweld/code"
        nested.mkdir(parents=True)
        with self.assertRaisesRegex(common.PortableError, "repository itself"):
            common.assert_repository(nested)

    def test_vea_remote_is_rejected_before_local_state_is_written(self):
        self.git("remote", "set-url", "origin", "https://github.com/cute0prog/jeet.git")
        with self.assertRaisesRegex(common.PortableError, "origin"):
            common.assert_repository(self.root)
        self.assertFalse((self.root / ".local").exists())

    def test_foreign_expected_remote_requires_correct_clone_setup(self):
        self.git("config", "--local", "jeet.expectedRemote", "https://github.com/cute0prog/jeet.git")
        with self.assertRaisesRegex(common.PortableError, "GitSetup"):
            common.assert_repository(self.root)

    def test_unmoved_inputs_blocks_scientific_root_acceptance(self):
        (self.root / "inputs").mkdir()
        with self.assertRaisesRegex(common.PortableError, "Root/inputs"):
            common.assert_repository(self.root)

    def test_git_excludes_machine_data_cache_and_venv_but_allows_sources(self):
        supplied = Path(__file__).resolve().parents[2] / ".gitignore"
        (self.root / ".gitignore").write_bytes(supplied.read_bytes())
        ignored = (
            ".local/machine.json", ".local/environment/LAST_CHECK.json",
            "inputs/EWELD.zip", "eweld/inputs/EWELD/tree/U1.csv",
            "eweld/cache/input_archive/example.manifest.json",
            "eweld/cache/preparation/example/preparation_summary.json",
            "eweld/results/reports/example/REPORT.json",
            "eweld/.venv_paper310/pyvenv.cfg",
        )
        tracked_scope = (
            "tools/JEET.ps1", "eweld/code/jeet_portable/common.py",
            "eweld/configs/WEEKEND_PLAN.json", "eweld/environment/requirements.lock.txt",
            "eweld/docs/operations/guide.md", "eweld/tests/test_workspace_v2.py",
        )
        for name, expected in [(x, 0) for x in ignored] + [(x, 1) for x in tracked_scope]:
            with self.subTest(path=name):
                checked = subprocess.run(
                    ["git", "-C", str(self.root), "check-ignore", "--no-index", "--quiet", "--", name],
                    capture_output=True,
                )
                self.assertEqual(checked.returncode, expected)


class EnvironmentAndLockIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eweld-v2-boundary-fixture-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "jeet_eweld"
        self.vea = self.base / "jeet_vea"
        self.root.mkdir()
        self.vea.mkdir()

    def test_own_environment_accepted_and_vea_or_base_rejected(self):
        owned = self.root / "eweld/.venv_paper310"
        foreign = self.vea / "vea/.venv_paper310"
        base_python = self.base / "python310"
        for prefix, executable, base, allowed in (
            (owned, owned / "Scripts/python.exe", base_python, True),
            (foreign, foreign / "Scripts/python.exe", base_python, False),
            (owned, foreign / "Scripts/python.exe", base_python, False),
            (base_python, base_python / "python.exe", base_python, False),
        ):
            with self.subTest(prefix=str(prefix), executable=str(executable)):
                with mock.patch.object(sys, "prefix", str(prefix)), \
                     mock.patch.object(sys, "base_prefix", str(base)), \
                     mock.patch.object(sys, "executable", str(executable)):
                    report = common.owned_environment(self.root, required=False)
                    self.assertEqual(report["environment_is_eweld_owned"], allowed)
                    if allowed:
                        self.assertEqual(common.owned_environment(self.root)["status"], "OWNED_ENVIRONMENT")
                    else:
                        with self.assertRaises(common.PortableError):
                            common.owned_environment(self.root)
        self.assertEqual(list(self.vea.iterdir()), [])

    def test_local_workspace_lock_and_marker_do_not_touch_vea(self):
        sentinel = self.vea / "preserve.txt"
        sentinel.write_text("VEA state is separate", encoding="utf-8")
        before = common.sha256_file(sentinel)
        other_eweld = self.base / "office_eweld"
        other_eweld.mkdir()
        marker = self.root / ".local/ACTIVE_OPERATION.json"
        with common.workspace_lock(self.root, "fixture-check"):
            record = json.loads(marker.read_text(encoding="utf-8"))
            self.assertEqual(record["dataset"], "EWELD")
            self.assertEqual(record["action"], "fixture-check")
            with self.assertRaises(common.PortableError):
                with common.workspace_lock(self.root):
                    self.fail("A second writer entered the same root")
            with common.workspace_lock(other_eweld, "independent-root"):
                self.assertTrue(marker.exists())
        self.assertFalse(marker.exists())
        self.assertTrue((self.root / ".local/WORK.lock").is_file())
        self.assertFalse((self.root / "eweld/results/WORK.lock").exists())
        self.assertEqual(common.sha256_file(sentinel), before)
        self.assertEqual(list(self.vea.iterdir()), [sentinel])

    @unittest.skipIf(os.name == "nt", "Only the isolated POSIX fallback is exercised by this fixture")
    def test_cooperative_gpu_lock_serializes_distinct_roots(self):
        second_root = self.base / "other_eweld"
        second_root.mkdir()
        lock_home = self.base / "fixture_locks"
        with common.gpu_lease(self.root, "fixture", fallback_directory=lock_home) as report:
            self.assertTrue(report["cooperative_only"])
            self.assertFalse(report["vea_participation_verified"])
            self.assertTrue(report["manual_serial_scheduling_required"])
            with self.assertRaises(common.PortableError):
                with common.gpu_lease(second_root, "blocked", fallback_directory=lock_home):
                    self.fail("A second cooperating root acquired the same lock")
            self.assertFalse((second_root / ".local/GPU_LEASE.json").exists())
        with common.gpu_lease(second_root, "after-release", fallback_directory=lock_home):
            self.assertTrue((second_root / ".local/GPU_LEASE.json").is_file())
        self.assertFalse((self.root / ".local/GPU_LEASE.json").exists())
        self.assertFalse((second_root / ".local/GPU_LEASE.json").exists())
        self.assertEqual(list(self.vea.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
