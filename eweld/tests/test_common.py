import csv
import errno
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from jeet_portable import common


class AtomicAndLockTests(unittest.TestCase):
    def test_create_replace_unicode_and_exact_readback(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub/결과.json"
            common.atomic_json(p, {"a": "한글", "b": None})
            self.assertEqual(json.loads(p.read_text()), {"a": "한글", "b": None})
            common.atomic_json(p, {"replaced": True})
            self.assertEqual(json.loads(p.read_text()), {"replaced": True})
            self.assertEqual(list(p.parent.glob("*.tmp.*")), [])

    def test_sharing_denial_retry_is_finite(self):
        with mock.patch.object(common.time, "sleep"):
            operation = mock.Mock(side_effect=PermissionError(errno.EACCES, "sharing"))
            with self.assertRaises(PermissionError):
                common.retry_io(operation)
            self.assertEqual(operation.call_count, len(common.RETRIES) + 1)

    def test_invalid_path_is_not_retried_as_permission_failure(self):
        operation = mock.Mock(side_effect=OSError(errno.EINVAL, "bad path"))
        with self.assertRaises(OSError):
            common.retry_io(operation)
        self.assertEqual(operation.call_count, 1)

    def test_postcommit_readback_failure_does_not_repeat_commit(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.json"
            native_read = Path.read_bytes
            reads = [0]
            def intermittent(path):
                if path == p and reads[0] == 0:
                    reads[0] += 1
                    raise PermissionError(errno.EACCES, "scanner")
                return native_read(path)
            with mock.patch.object(Path, "read_bytes", intermittent), mock.patch.object(common.os, "replace", wraps=common.os.replace) as move, mock.patch.object(common.time, "sleep"):
                common.atomic_json(p, {"ok": True})
                self.assertEqual(move.call_count, 1)

    def test_corrupt_readback_is_error(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Path, "read_bytes", return_value=b"wrong"):
            with self.assertRaises(common.PortableError):
                common.atomic_json(Path(d) / "out.json", {"ok": True})

    def test_workspace_lock_rejects_second_writer_and_releases(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with common.workspace_lock(root):
                with self.assertRaises(common.PortableError):
                    with common.workspace_lock(root):
                        pass
            with common.workspace_lock(root):
                pass

    def test_csv_dictionary_semantics_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.csv"
            common.atomic_csv(p, [{"id": "U01", "value": None}, {"id": "U2", "value": 0.123}], ["id", "value"])
            with p.open(newline="") as f:
                self.assertEqual(list(csv.DictReader(f)), [{"id": "U01", "value": ""}, {"id": "U2", "value": "0.123"}])


if __name__ == "__main__":
    unittest.main()
