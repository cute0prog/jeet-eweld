"""Auditable, finite-retry local I/O shared by the preparation utilities."""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import uuid

VERSION = "JEET_EWELD_SEPARATE_WORKSPACE_V2"
RETRIES = (0.05, 0.1, 0.2, 0.4, 0.8, 1.2)
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PACKAGE_ROOT.parent
EXPECTED_REMOTE = "https://github.com/cute0prog/jeet-eweld.git"
DATASET_ID = "EWELD"
GPU_MUTEX_NAME = r"Global\JEET_GPU0_SINGLE_WORKER_V1"


class PortableError(RuntimeError):
    pass


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def log(message):
    print(f"[{utc_now()}] {message}", flush=True)


def retry_io(operation):
    for attempt in range(len(RETRIES) + 1):
        try:
            return operation()
        except OSError as exc:
            transient = exc.errno in {errno.EACCES, errno.EPERM, errno.EBUSY}
            transient |= getattr(exc, "winerror", None) in {5, 32, 33}
            if not transient or attempt == len(RETRIES):
                raise
            time.sleep(RETRIES[attempt])


def assert_no_reparse(path):
    path = Path(os.path.abspath(os.fspath(path)))
    for part in [*reversed(path.parents), path]:
        try:
            st = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode) or (getattr(st, "st_file_attributes", 0) & 0x400):
            raise PortableError(f"Symlink/junction is not allowed: {part}")
    return path


def sha256_file(path):
    path = assert_no_reparse(path)
    def read():
        before = path.stat()
        value = hashlib.sha256()
        size = 0
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                value.update(block)
                size += len(block)
        after = path.stat()
        key = lambda x: (x.st_size, x.st_mtime_ns, x.st_ctime_ns, x.st_ino)
        if key(before) != key(after) or size != before.st_size:
            raise PortableError(f"File changed while hashing: {path}")
        return value.hexdigest()
    return retry_io(read)


def fingerprint(obj):
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_bytes(path, content):
    path = assert_no_reparse(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    try:
        def write():
            with temporary.open("wb") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
        retry_io(write)
        retry_io(lambda: os.replace(temporary, path))
        actual = retry_io(path.read_bytes)
        if actual != content:
            raise PortableError(f"Atomic write readback differs: {path}")
    finally:
        if temporary.exists():
            try:
                retry_io(temporary.unlink)
            except OSError:
                log(f"Temporary file retained after locked cleanup: {temporary}")


def atomic_json(path, obj):
    atomic_bytes(path, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def atomic_csv(path, df_or_rows, fields=None):
    """Retain csv.DictWriter formatting for the unchanged B2 semantic writer."""
    out = io.StringIO(newline="")
    if fields is None:
        fields = list(df_or_rows.columns)
        rows = df_or_rows.to_dict(orient="records")
    else:
        rows = df_or_rows
    writer = csv.DictWriter(out, fieldnames=list(fields), extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, out.getvalue().encode("utf-8"))


def atomic_npz(path, **arrays):
    import numpy as np
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    atomic_bytes(path, buffer.getvalue())


def load_json(path):
    return json.loads(retry_io(lambda: Path(path).read_text(encoding="utf-8-sig")))


def safe_relative(root, value):
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise PortableError("Invalid relative path")
    parts = value.split("/")
    if any(x in {"", ".", ".."} for x in parts):
        raise PortableError("Invalid relative path")
    result = assert_no_reparse(Path(root).joinpath(*parts))
    result.relative_to(Path(root).resolve())
    return result


def normalized_remote(value):
    value = str(value).strip().rstrip("/").lower()
    if value.startswith("git@github.com:"):
        value = "https://github.com/" + value[len("git@github.com:"):]
    return value[:-4] if value.endswith(".git") else value


def assert_repository(root):
    root = assert_no_reparse(root)
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                              encoding="utf-8", errors="replace", timeout=30)
    top = git("rev-parse", "--show-toplevel")
    if top.returncode or os.path.normcase(str(Path(top.stdout.strip()).resolve())) != os.path.normcase(str(root.resolve())):
        raise PortableError("Root must be the dedicated EWELD Git repository itself; use 00_INSTALL.ps1.")
    remote = git("remote", "get-url", "origin")
    if remote.returncode or normalized_remote(remote.stdout) != normalized_remote(EXPECTED_REMOTE):
        raise PortableError("The repository origin is not cute0prog/jeet-eweld; no VEA workspace may be used.")
    expected = git("config", "--local", "--get", "jeet.expectedRemote")
    if expected.returncode or normalized_remote(expected.stdout) != normalized_remote(EXPECTED_REMOTE):
        raise PortableError("Set this clone's expected remote with tools/JEET.ps1 -Action GitSetup first.")
    if (root / "inputs").exists():
        raise PortableError("Root/inputs is still present. Complete the installer's one-time eweld/inputs layout step.")
    return {"dataset": DATASET_ID, "repository_root": str(root), "expected_remote": EXPECTED_REMOTE,
            "origin_verified": True, "expected_remote_config_verified": True}


def owned_environment(root, *, required=True):
    root = assert_no_reparse(root)
    expected = assert_no_reparse(root / "eweld/.venv_paper310")
    actual_prefix = Path(sys.prefix).resolve()
    actual_executable = Path(sys.executable).absolute()
    # A base Python may create the environment, but cannot execute EWELD work
    # through another project's venv. VEA paths are never selected implicitly.
    matches_prefix = os.path.normcase(str(actual_prefix)) == os.path.normcase(str(expected.resolve()))
    try:
        actual_executable.relative_to(expected)
        executable_inside = True
    except ValueError:
        executable_inside = False
    isolated = sys.prefix != sys.base_prefix
    report = {"status": "OWNED_ENVIRONMENT" if matches_prefix and executable_inside and isolated else "FOREIGN_ENVIRONMENT_REJECTED",
              "expected_prefix": str(expected), "actual_prefix": str(actual_prefix),
              "python_exe": sys.executable, "base_prefix": sys.base_prefix,
              "virtual_environment": isolated, "environment_is_eweld_owned": matches_prefix and executable_inside and isolated}
    if required and not report["environment_is_eweld_owned"]:
        raise PortableError("Use EWELD's own eweld/.venv_paper310. Run tools/JEET.ps1 -Action CreateEnv; VEA/base environments are not accepted.")
    return report


@contextlib.contextmanager
def workspace_lock(root, action="operation"):
    """Same OS lock as transfer.py. Persistent file is not a stale lock."""
    path = assert_no_reparse(Path(root) / ".local/WORK.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = retry_io(lambda: path.open("a+b"))
    acquired = False
    owner = uuid.uuid4().hex
    marker = path.parent / "ACTIVE_OPERATION.json"
    try:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as exc:
            raise PortableError("Another EWELD preparation/transfer is active; wait for it to finish.") from exc
        atomic_json(marker, {"dataset": DATASET_ID, "tool": VERSION, "action": action,
                             "pid": os.getpid(), "owner": owner, "started_utc": utc_now()})
        yield
    finally:
        if acquired:
            try:
                if marker.exists() and load_json(marker).get("owner") == owner:
                    retry_io(marker.unlink)
            except (OSError, ValueError):
                log("A local operation marker was retained; OS lock ownership remains authoritative.")
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


@contextlib.contextmanager
def gpu_lease(root, purpose, *, fallback_directory=None):
    """Cross-repository cooperative GPU lease, not a lock on nonparticipants.

    VEA must use the same named mutex to participate. Without that integration,
    users still schedule the two datasets sequentially. This is explicit in the
    returned audit and does not read or change any VEA file or environment.
    """
    root = assert_no_reparse(root)
    info = {"name": GPU_MUTEX_NAME, "purpose": purpose, "dataset": DATASET_ID,
            "pid": os.getpid(), "started_utc": utc_now(), "cooperative_only": True,
            "vea_participation_verified": False, "manual_serial_scheduling_required": True}
    acquired = False
    handle = None
    kernel = None
    stream = None
    marker = root / ".local/GPU_LEASE.json"
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
            kernel.CreateMutexW.restype = wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel.WaitForSingleObject.restype = wintypes.DWORD
            kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
            kernel.ReleaseMutex.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel.CloseHandle.restype = wintypes.BOOL
            handle = kernel.CreateMutexW(None, False, GPU_MUTEX_NAME)
            if not handle:
                raise PortableError(f"Cannot create the shared GPU mutex, Windows error={ctypes.get_last_error()}")
            result = kernel.WaitForSingleObject(handle, 0)
            if result not in (0, 0x80):
                raise PortableError("Another cooperating JEET GPU operation is active, or the shared mutex is unavailable.")
            info["previous_mutex_abandoned"] = result == 0x80
        else:
            import fcntl
            folder = Path(fallback_directory) if fallback_directory else Path(tempfile.gettempdir())
            folder.mkdir(parents=True, exist_ok=True)
            path = assert_no_reparse(folder / "jeet_gpu0_single_worker_v1.lock")
            stream = path.open("a+b")
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise PortableError("Another cooperating JEET GPU operation is active.") from exc
            info["posix_fixture_lock"] = str(path)
        acquired = True
        atomic_json(marker, info)
        yield info
    finally:
        if acquired:
            try:
                if marker.exists() and load_json(marker).get("pid") == os.getpid():
                    retry_io(marker.unlink)
            except (OSError, ValueError):
                log("A local GPU marker was retained after cleanup; OS mutex ownership remains authoritative.")
            if kernel is not None:
                kernel.ReleaseMutex(handle)
            elif stream is not None:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        if handle and kernel is not None:
            kernel.CloseHandle(handle)
        if stream is not None:
            stream.close()


def source_fingerprint():
    entries = []
    for base in ("code", "configs", "scripts", "environment"):
        folder = PACKAGE_ROOT / base
        if folder.exists():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".py", ".json", ".ps1", ".txt"}:
                    entries.append({"path": path.relative_to(REPOSITORY_ROOT).as_posix(), "sha256": sha256_file(path)})
    for path in sorted((REPOSITORY_ROOT / "tools").rglob("*")):
        if path.is_file() and path.suffix.lower() in {".py", ".ps1", ".json", ".txt"}:
            entries.append({"path": path.relative_to(REPOSITORY_ROOT).as_posix(), "sha256": sha256_file(path)})
    provenance = PACKAGE_ROOT / "SOURCE_PROVENANCE.json"
    if provenance.exists():
        entries.append({"path": provenance.relative_to(REPOSITORY_ROOT).as_posix(), "sha256": sha256_file(provenance)})
    return {"digest": fingerprint(entries), "files": entries}


def verify_vendor_assets():
    manifest = load_json(PACKAGE_ROOT / "SOURCE_PROVENANCE.json")
    records = manifest["files"]
    if not records:
        raise PortableError("Empty source provenance manifest")
    for row in records:
        path = safe_relative(PACKAGE_ROOT, row["path"])
        if path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]:
            raise PortableError(f"Unmodified vendor/reference asset differs: {row['path']}")
    return {"status": "PASS", "files_checked": len(records),
            "original_archive_sha256": manifest["original_archive_sha256"],
            "manifest_sha256": sha256_file(PACKAGE_ROOT / "SOURCE_PROVENANCE.json")}
