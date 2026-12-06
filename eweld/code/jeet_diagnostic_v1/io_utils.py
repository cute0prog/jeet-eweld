"""Small, durable I/O helpers. All writes are to this tool's new outputs."""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone
import uuid
import zipfile


class DiagnosticError(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]


def say(message):
    print("[" + utc_now() + "] " + str(message), flush=True)


def retry_io(operation):
    """Bounded retry for short antivirus/indexer sharing conflicts only."""
    for attempt in range(6):
        try:
            return operation()
        except OSError as exc:
            if attempt == 5 or not (isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32, 33)):
                raise
            time.sleep(min(0.15 * (2 ** attempt), 1.2))


def hash_file(path):
    def operation():
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    return retry_io(operation)


def file_record(path):
    path = Path(path)
    return {"sha256": hash_file(path), "bytes": path.stat().st_size}


def load_json(path):
    return json.loads(retry_io(lambda: Path(path).read_text(encoding="utf-8-sig")))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing_" + uuid.uuid4().hex)
    # Leave an unfinished unique temporary as evidence if an operation fails.
    with temporary.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    retry_io(lambda: os.replace(str(temporary), str(path)))


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write_text(path, text):
    atomic_bytes(path, text.encode("utf-8"))


def within(root, relative):
    root = Path(root).resolve()
    rel = Path(str(relative).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts or ":" in str(rel):
        raise DiagnosticError("Unsafe relative path: " + str(relative))
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise DiagnosticError("Path escapes expected directory: " + str(relative))
    return target


def verify_file(path, expected):
    path = Path(path)
    if not path.is_file():
        raise DiagnosticError("Required file missing: " + str(path))
    actual = file_record(path)
    if actual["sha256"] != expected["sha256"] or actual["bytes"] != int(expected["bytes"]):
        raise DiagnosticError("Input identity mismatch: " + str(path) + "; expected=" + str(expected) + "; actual=" + str(actual))
    return actual


def csv_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


class CSVStream:
    """Unique attempt output; callers publish only after close/hash success."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("x", encoding="utf-8-sig", newline="")
        self.writer = None
        self.rows = 0

    def write(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.f, fieldnames=list(row), extrasaction="raise")
            self.writer.writeheader()
        self.writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
        self.rows += 1

    def close(self):
        if not self.f.closed:
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def write_csv(path, rows):
    with CSVStream(path) as sink:
        for row in rows:
            sink.write(row)
        return sink.rows


def exact_workspace_lock(root, expected_common_sha256, action):
    """Use the installed, accepted same-workspace lock, never a GPU lease."""
    root = Path(root).resolve()
    helper = root / "eweld/code/jeet_portable/common.py"
    if not helper.is_file() or hash_file(helper) != expected_common_sha256:
        raise DiagnosticError("Installed shared workspace helper is missing or differs from the accepted source: " + str(helper) + ". Preserve it and collect the current source; no lock is bypassed.")
    module = importlib.import_module("jeet_portable.common")
    if Path(module.__file__).resolve() != helper:
        raise DiagnosticError("A different jeet_portable.common was imported: " + str(module.__file__))
    return module.workspace_lock(root, action)


def export_evidence(root, selected_dir, return_dir, name, status):
    """Export only our generated text/CSV diagnostics, never original arrays."""
    root, selected_dir, return_dir = Path(root), Path(selected_dir), Path(return_dir)
    return_dir.mkdir(parents=True, exist_ok=True)
    selected_dir = selected_dir.resolve()
    entries = []
    for path in sorted(selected_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".json", ".jsonl", ".csv", ".md", ".txt", ".py", ".ps1") and not any(".writing_" in p for p in path.parts):
            if path.is_symlink() or selected_dir not in path.resolve().parents:
                raise DiagnosticError("Unexpected external link in generated evidence: " + str(path))
            entries.append((path.relative_to(selected_dir).as_posix(), path))
    manifest = {"schema": "JEET_EWELD_NOFIT_EVIDENCE_MANIFEST_V1", "status": status,
                "source_relative_path": selected_dir.relative_to(root.resolve()).as_posix(),
                "files": [{"path": r, **file_record(p)} for r, p in entries],
                "self_excluded": True, "full_target_prediction_arrays_included": False,
                "checkpoints_included": False, "raw_data_or_virtual_environment_included": False,
                "fit_count": 0, "model_predict_count": 0,
                "note": "Hashes establish artifact integrity. Scientific diagnostic completeness is separately recorded in DIAGNOSTIC_AUDIT.json."}
    path = return_dir / (name + "_" + stamp() + ".zip")
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        z.writestr("FILE_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for rel, item in entries:
            z.write(item, rel)
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            raise DiagnosticError("Evidence ZIP CRC failed: " + bad)
    receipt = {"status": status, "path": str(path), **file_record(path), "files": len(entries),
               "created_at": utc_now(), "fit_count": 0, "model_predict_count": 0}
    write_json(path.with_suffix(".receipt.json"), receipt)
    write_text(path.with_suffix(".zip.sha256"), receipt["sha256"] + "  " + path.name + "\n")
    say("RETURN ZIP " + str(path))
    say("SHA256 " + receipt["sha256"] + " | status=" + str(status))
    return receipt
