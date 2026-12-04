"""Folder-based, hash-verified transfer of the JEET EWELD workspace.

Public API: pack(root, destination, include_prepared=False), verify(bundle_root),
restore(bundle_root, root). ROOT itself is the dedicated jeet-eweld Git root.
Committed source is included as evidence and compared with the receiving clone;
restore only copies EWELD input/cache/result files, never source or .git data.
Both worktrees must have the same clean committed HEAD and expected remote.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import errno
import hashlib
import itertools
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import subprocess
import time
import uuid


SCHEMA = "JEET_EWELD_SEPARATE_TRANSFER_V2"
DATASET = "EWELD"
EXPECTED_REMOTE = "https://github.com/cute0prog/jeet-eweld.git"
PROJECT = "jeet-eweld"
MANIFEST_NAME = "JEET_TRANSFER_MANIFEST.json"
BUNDLE_LOCK = ".JEET_TRANSFER.lock"
MAX_MANIFEST_BYTES = 128 * 1024 * 1024
MAX_FILES = 500_000
MAX_TOTAL_BYTES = (1 << 63) - 1
CHUNK_SIZE = 1024 * 1024
RETRY_DELAYS = (0.05, 0.10, 0.20, 0.40, 0.80)
DISK_RESERVE_BYTES = 16 * 1024 * 1024
EXCLUDED_NAMES = frozenset({
    ".git", ".local", ".venv", ".venv_paper310", "venv", "env", "envs", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "local.json", ".env", "vea",
})
EXCLUDED_WORKSPACE_PATHS = frozenset({
    "eweld/results/work.lock", "eweld/results/current_preparation.json",
    "eweld/cache/current_preparation.json",
})
EXCLUDED_WORKSPACE_SUBTREES = ("eweld/results/latest",)
SOURCE_SUBTREES = ("tools", "eweld/code", "eweld/scripts", "eweld/configs",
                   "eweld/environment", "eweld/docs", "eweld/tests")
SOURCE_TOP_FILES = frozenset({".gitignore", ".gitattributes", "README.md", "README_KO.md", "LICENSE", "LICENSE.txt",
    "eweld/.gitattributes", "eweld/README.md", "eweld/README_KO.md", "eweld/SOURCE_PROVENANCE.json"})
SOURCE_SUFFIXES = frozenset({".py", ".ps1", ".json", ".txt", ".md", ".csv", ".yaml", ".yml", ".toml", ".ini", ".cfg"})
DATA_SUBTREES = ("eweld/inputs", "eweld/results", "eweld/cache")
TEMP_RE = re.compile(r"^\.jeet-transfer-[0-9a-f]{32}\.tmp$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
RESERVED_RE = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", re.I)
LIMITATIONS = [
    "File-level integrity and portability only; no checkpoint semantic validation.",
    "Identical cross-GPU or cross-runtime numerical trajectories are not guaranteed.",
    "Virtual environments, Git metadata and all .local machine settings/logs are excluded.",
    "Mutable eweld/results/latest indexes and CURRENT_PREPARATION.json pointers are excluded; regenerate them on the target PC.",
    "Receiving Git HEAD and committed source bytes must match; source files are not restored by this data importer.",
    "SHA256 detects accidental differences; this manifest is not a digital signature.",
]


class TransferError(RuntimeError):
    """A transfer failed closed; existing conflicting files were not replaced."""


def _retry(operation):
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return operation()
        except OSError as exc:
            retryable = exc.errno in {errno.EACCES, errno.EPERM, errno.EBUSY,
                                      getattr(errno, "ETXTBSY", -1)}
            retryable = retryable or getattr(exc, "winerror", None) in {5, 32, 33}
            if not retryable or attempt == len(RETRY_DELAYS):
                raise
            time.sleep(RETRY_DELAYS[attempt])


def _is_link(path: Path) -> bool:
    try:
        item = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(item.st_mode) or bool(
        getattr(item, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _safe_absolute(path) -> Path:
    result = Path(os.path.abspath(os.fspath(path)))
    for item in [*reversed(result.parents), result]:
        if _is_link(item):
            raise TransferError(f"Symlink or reparse point is not allowed: {item}")
    return result


def _disjoint(first: Path, second: Path) -> None:
    left, right = os.path.normcase(str(first.resolve())), os.path.normcase(str(second.resolve()))
    try:
        common = os.path.commonpath((left, right))
    except ValueError:  # Different Windows drive letters.
        return
    if common in {left, right}:
        raise TransferError("Workspace and transfer bundle must be disjoint directories.")


def _source_path(value: str) -> bool:
    if value in SOURCE_TOP_FILES:
        return True
    return any(value.startswith(prefix + "/") for prefix in SOURCE_SUBTREES)


def _data_path(value: str) -> bool:
    return any(value.startswith(prefix + "/") for prefix in DATA_SUBTREES)


def _allowed_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or len(value) > 2048:
        raise TransferError("Invalid manifest path length or type.")
    if "\\" in value or any(c in '<>:"|?*' or ord(c) < 32 for c in value):
        raise TransferError(f"Unsafe manifest path: {value!r}")
    path = PurePosixPath(value)
    parts = value.split("/")
    if path.is_absolute() or PureWindowsPath(value).is_absolute() or len(parts) > 128:
        raise TransferError(f"Absolute or excessively nested path: {value!r}")
    if any(p in {"", ".", ".."} or p.endswith((" ", ".")) or RESERVED_RE.match(p)
           for p in parts):
        raise TransferError(f"Nonportable manifest path: {value!r}")
    if not _source_path(value) and not _data_path(value):
        raise TransferError(f"Path is outside the owned EWELD trees: {value!r}")
    if any(p.casefold() in EXCLUDED_NAMES or TEMP_RE.match(p) for p in parts):
        raise TransferError(f"Excluded path in transfer manifest: {value!r}")
    folded = value.casefold()
    if folded in EXCLUDED_WORKSPACE_PATHS or any(
        folded == prefix or folded.startswith(prefix + "/")
        for prefix in EXCLUDED_WORKSPACE_SUBTREES
    ):
        raise TransferError("Workspace locks and mutable current/latest indexes must not be transferred.")
    if _source_path(value) and value not in SOURCE_TOP_FILES:
        if path.name not in {".gitattributes", ".gitignore"} and path.suffix.lower() not in SOURCE_SUFFIXES:
            raise TransferError(f"Unreviewed source file type in Git handoff: {value}")
        if re.fullmatch(r"U[0-9]+\.csv", path.name, re.I):
            raise TransferError(f"Raw customer CSV must not be committed as source: {value}")
    return path


def _safe_child(base: Path, relative: str) -> Path:
    path = base.joinpath(*_allowed_path(relative).parts)
    for item in [*reversed(path.parents), path]:
        if _is_link(item):
            raise TransferError(f"Symlink or reparse point is not allowed: {item}")
        if item != path and item.exists() and not item.is_dir():
            raise TransferError(f"Parent is not a directory: {item}")
    return path


def _stat_key(item):
    return (item.st_size, item.st_mtime_ns, item.st_ctime_ns,
            getattr(item, "st_dev", None), getattr(item, "st_ino", None))


def _file_record(path: Path, relative: str) -> dict:
    _safe_absolute(path)
    def read():
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            raise TransferError(f"Only regular files can be transferred: {path}")
        digest, count = hashlib.sha256(), 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                digest.update(chunk)
                count += len(chunk)
        after = path.stat()
        if _stat_key(before) != _stat_key(after) or count != before.st_size:
            raise TransferError(f"File changed while being read: {path}")
        return {"path": relative, "bytes": count, "sha256": digest.hexdigest()}
    return _retry(read)


def _excluded(relative: str) -> bool:
    folded = relative.casefold()
    return (any(p.casefold() in EXCLUDED_NAMES for p in relative.split("/"))
            or folded in EXCLUDED_WORKSPACE_PATHS
            or any(folded == prefix or folded.startswith(prefix + "/")
                   for prefix in EXCLUDED_WORKSPACE_SUBTREES))


def _directory_allowed(relative: str) -> bool:
    # Validate directory spelling with a synthetic filename under the same path.
    if _excluded(relative):
        return False
    roots = SOURCE_SUBTREES + DATA_SUBTREES
    if not any(relative == prefix or relative.startswith(prefix + "/")
               or prefix.startswith(relative + "/") for prefix in roots):
        return False
    probe = relative + "/_directory_probe.py"
    if relative == "eweld":
        probe = "eweld/code/_directory_probe.py"
    _allowed_path(probe)
    return True


def _walk_files(base: Path, start: Path, *, payload: bool, allow_temps: bool):
    _safe_absolute(start)
    if not start.exists():
        return
    if not start.is_dir():
        raise TransferError(f"Expected a directory: {start}")
    for current, directories, filenames in os.walk(start, followlinks=False):
        current = Path(current)
        kept = []
        for name in sorted(directories, key=str.casefold):
            child = current / name
            relative = child.relative_to(base).as_posix()
            if _excluded(relative):
                if payload:
                    raise TransferError(f"Excluded directory present in bundle: {relative}")
                continue
            if _is_link(child):
                raise TransferError(f"Symlink or junction directory: {child}")
            if not _directory_allowed(relative):
                raise TransferError(f"Unexpected bundle/data subtree: {relative}")
            kept.append(name)
        directories[:] = kept
        for name in sorted(filenames, key=str.casefold):
            child = current / name
            relative = child.relative_to(base).as_posix()
            if TEMP_RE.match(name) and allow_temps:
                if _is_link(child) or not child.is_file():
                    raise TransferError(f"Unsafe interrupted temporary file: {child}")
                continue
            if _excluded(relative):
                if payload:
                    raise TransferError(f"Excluded file present in bundle: {relative}")
                continue
            _allowed_path(relative)
            yield child, relative


def _collect(root: Path, include_prepared: bool, *, payload=False,
             allow_temps=False, source_git=None):
    """Hash tracked owned source and the selected data trees, never other projects."""
    records, seen, spellings = [], set(), {}
    if payload:
        paths = _walk_files(root, root, payload=True, allow_temps=allow_temps)
    else:
        metadata = source_git if source_git is not None else _git_metadata(root)
        tracked = ((_safe_child(root, relative), relative) for relative in metadata["tracked_paths"])
        data = (_walk_files(root, root / prefix, payload=False, allow_temps=False)
                for prefix in DATA_SUBTREES if include_prepared or prefix != "eweld/cache")
        paths = itertools.chain(tracked, itertools.chain.from_iterable(data))
    for child, relative in paths:
        if not include_prepared and relative.startswith("eweld/cache/"):
            raise TransferError("Cache appears although include_prepared is false.")
        parts = relative.split("/")
        for i in range(1, len(parts) + 1):
            prefix = "/".join(parts[:i])
            prior = spellings.setdefault(prefix.casefold(), prefix)
            if prior != prefix:
                raise TransferError(f"Windows directory/file spelling collision: {relative}")
        folded = relative.casefold()
        if folded in seen:
            raise TransferError(f"Windows case-insensitive path collision: {relative}")
        seen.add(folded)
        records.append(_file_record(child, relative))
        if len(records) > MAX_FILES:
            raise TransferError("Transfer file-count limit exceeded.")
    return sorted(records, key=lambda row: row["path"])


def _check_payload_layout(payload: Path, *, allow_temps=False):
    # Also inspect empty directories: VEA/env folders cannot hide in a bundle.
    for _ in _walk_files(payload, payload, payload=True, allow_temps=allow_temps):
        pass


def _check_bundle_layout(bundle: Path, *, allow_temps=False):
    if not bundle.exists():
        return
    if not bundle.is_dir():
        raise TransferError("Bundle destination is not a directory.")
    for child in bundle.iterdir():
        if allow_temps and TEMP_RE.match(child.name):
            if _is_link(child) or not child.is_file():
                raise TransferError(f"Unsafe interrupted temporary file: {child}")
            continue
        if child.name not in {"payload", MANIFEST_NAME, BUNDLE_LOCK}:
            raise TransferError(f"Unexpected file in bundle directory: {child.name}")
        if _is_link(child):
            raise TransferError(f"Bundle contains a symlink or reparse point: {child}")
    _check_payload_layout(bundle / "payload", allow_temps=allow_temps)


def _clean_temps(directories):
    """Remove only our reserved, unique interrupted-copy filenames under lock."""
    for directory in set(directories):
        _safe_absolute(directory)
        if not directory.exists():
            continue
        for item in directory.iterdir():
            if TEMP_RE.match(item.name):
                if _is_link(item) or not item.is_file():
                    raise TransferError(f"Unsafe interrupted temporary file: {item}")
                _retry(item.unlink)


class _FileLock:
    def __init__(self, path: Path, create: bool):
        self.path, self.create, self.stream, self.absent = path, create, None, False

    def __enter__(self):
        _safe_absolute(self.path)
        if self.create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() and not self.create:
            self.absent = True
            return self
        try:
            self.stream = _retry(lambda: self.path.open("a+b" if self.create else "rb"))
            if self.create:
                self.stream.seek(0, 2)
                if self.stream.tell() == 0:
                    self.stream.write(b"0")
                    self.stream.flush()
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.identity = (os.fstat(self.stream.fileno()).st_dev,
                             os.fstat(self.stream.fileno()).st_ino)
            return self
        except OSError as exc:
            if self.stream:
                self.stream.close()
                self.stream = None
            raise TransferError(f"Workspace/bundle is busy or lock cannot be read: {self.path}") from exc

    def validate(self):
        if self.absent:
            if self.path.exists():
                raise TransferError("A workspace lock appeared while copying; repeat after the active operation ends.")
        else:
            _safe_absolute(self.path)
            current = self.path.stat()
            if self.identity != (current.st_dev, current.st_ino):
                raise TransferError("The workspace lock was replaced during transfer.")

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                self.validate()
        finally:
            if self.stream is not None:
                try:
                    self.stream.seek(0)
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
                finally:
                    self.stream.close()


def _normalize_remote(value: str) -> str:
    if not isinstance(value, str):
        raise TransferError("Expected a repository URL string.")
    value = value.strip().rstrip("/")
    if value.startswith("git@github.com:"):
        value = "https://github.com/" + value.split(":", 1)[1]
    elif value.startswith("ssh://git@github.com/"):
        value = "https://github.com/" + value.split("ssh://git@github.com/", 1)[1]
    if value.endswith(".git"):
        value = value[:-4]
    if value.casefold() != EXPECTED_REMOTE[:-4].casefold():
        raise TransferError("Wrong repository: expected cute0prog/jeet-eweld, never the VEA/jeet repository.")
    return EXPECTED_REMOTE


def _git_metadata(root: Path, *, require_clean=True, require_commit=True) -> dict:
    """Read repository identity without optional Git index/config writes."""
    _safe_absolute(root)
    for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
                     "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        if os.environ.get(variable):
            raise TransferError(f"Clear process-local {variable} before transfer; its value was not displayed or changed.")
    if not root.is_dir():
        raise TransferError("An existing dedicated Git clone is required at ROOT.")
    if not (root / ".git").is_dir() or _is_link(root / ".git"):
        raise TransferError("The dedicated EWELD repository must have ROOT/.git directly.")
    def git(*args, optional=False):
        try:
            result = subprocess.run(
                ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", str(root), *args],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                encoding="utf-8", errors="strict", timeout=30,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"},
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
            raise TransferError(f"Git identity check could not complete: {exc}") from exc
        if result.returncode and not optional:
            raise TransferError("Git identity check failed: " + result.stderr.strip()[:500])
        return result
    top = git("rev-parse", "--show-toplevel").stdout.strip()
    if os.path.normcase(str(Path(top).resolve())) != os.path.normcase(str(root.resolve())):
        raise TransferError("ROOT must be the actual Git top-level directory, not ROOT/code or a parent repository.")
    origins = git("config", "--get-all", "remote.origin.url").stdout.splitlines()
    if len(origins) != 1:
        raise TransferError("Exactly one origin URL is required.")
    origin = _normalize_remote(origins[0])
    configured = git("config", "--get-all", "jeet.expectedRemote", optional=True)
    if configured.returncode not in {0, 1}:
        raise TransferError("Cannot inspect jeet.expectedRemote.")
    expected_values = configured.stdout.splitlines()
    if len(expected_values) > 1:
        raise TransferError("Multiple jeet.expectedRemote values are not allowed.")
    expected = _normalize_remote(expected_values[0]) if expected_values else origin
    result = git("rev-parse", "--verify", "HEAD^{commit}", optional=True)
    head = result.stdout.strip() if result.returncode == 0 else None
    if require_commit and not head:
        raise TransferError("Save and commit the EWELD source before Export/Import; HEAD does not yet exist.")
    if head is not None and not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", head):
        raise TransferError("Unrecognized Git HEAD hash.")
    dirty = bool(git("status", "--porcelain=v1", "--untracked-files=all").stdout)
    if require_clean and dirty:
        raise TransferError("EWELD Git worktree is dirty. Review and Save/Push source changes before Export/Import.")
    tracked_paths = []
    for entry in git("ls-files", "-v", "-z").stdout.split("\0"):
        if not entry:
            continue
        if len(entry) < 3 or entry[0] != "H" or entry[1] != " ":
            raise TransferError("Transfer does not accept Git skip-worktree/assume-unchanged or unmerged entries.")
        relative = entry[2:]
        _allowed_path(relative)
        if not _source_path(relative):
            raise TransferError(f"Raw/cache/results must not be tracked in Git: {relative}")
        tracked_paths.append(relative)
    if require_commit and not tracked_paths:
        raise TransferError("Committed EWELD source list is empty.")
    return {"status": "GIT_WORKTREE", "head": head, "dirty": dirty,
            "origin": origin, "expected_remote": expected,
            "tracked_paths": sorted(tracked_paths)}


def _workspace_layout(root: Path, *, require_inputs=False):
    if (root / "inputs").exists() or _is_link(root / "inputs"):
        raise TransferError("Root-level inputs still exists. Finish adopting ROOT/inputs to ROOT/eweld/inputs before transfer.")
    for relative in ["eweld/code"] + (["eweld/inputs"] if require_inputs else []):
        path = _safe_absolute(root / relative)
        if not path.is_dir():
            raise TransferError(f"Expected final workspace directory: {relative}")


def _space_check(path: Path, required: int):
    existing = path
    while not existing.exists():
        existing = existing.parent
    free = shutil.disk_usage(existing).free
    budget = required + DISK_RESERVE_BYTES
    if free < budget:
        raise TransferError(f"Insufficient free space: need at least {budget} bytes, available {free} bytes.")


def _preflight_destination(base: Path, records: list[dict]):
    missing, same, conflicts = [], [], []
    for row in records:
        target = _safe_child(base, row["path"])
        if target.exists():
            if not target.is_file():
                conflicts.append(row["path"])
            elif _file_record(target, row["path"]) == row:
                same.append(row)
            else:
                conflicts.append(row["path"])
        else:
            missing.append(row)
    if conflicts:
        raise TransferError("Existing files differ; no files were replaced. Conflicts: " + ", ".join(conflicts[:12]))
    return missing, same


def _publish_new(temp: Path, target: Path):
    """Publish without replacing a pre-existing target, including on FAT/exFAT."""
    _safe_absolute(target)
    try:
        os.link(temp, target)
        return
    except FileExistsError:
        raise
    except OSError as exc:
        # No hard links on some removable drives. An exclusive reservation
        # still protects an existing user file before the atomic replacement.
        unsupported = exc.errno in {errno.EPERM, errno.EACCES, errno.ENOTSUP,
                                     getattr(errno, "EOPNOTSUPP", -1), errno.EXDEV}
        unsupported = unsupported or getattr(exc, "winerror", None) in {1, 50}
        if not unsupported:
            raise
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    identity = (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino)
    os.close(descriptor)
    try:
        _safe_absolute(target)
        current = target.stat()
        if identity != (current.st_dev, current.st_ino) or current.st_size != 0:
            raise TransferError(f"Exclusive destination reservation changed: {target}")
        os.replace(temp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            current = target.lstat()
            if identity == (current.st_dev, current.st_ino) and current.st_size == 0:
                target.unlink()
        raise


def _copy_new(source: Path, base: Path, row: dict):
    target = _safe_child(base, row["path"])
    def operation():
        target = _safe_child(base, row["path"])
        if target.exists():
            if _file_record(target, row["path"]) == row:
                return "SKIPPED_SAME_HASH"
            raise TransferError(f"Destination changed after preflight: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        _safe_absolute(source)
        _safe_absolute(target.parent)
        temporary = target.parent / f".jeet-transfer-{uuid.uuid4().hex}.tmp"
        try:
            before = source.stat()
            if not stat.S_ISREG(before.st_mode):
                raise TransferError(f"Source ceased to be a regular file: {source}")
            digest, count = hashlib.sha256(), 0
            with source.open("rb") as reader, temporary.open("xb") as writer:
                for chunk in iter(lambda: reader.read(CHUNK_SIZE), b""):
                    writer.write(chunk)
                    digest.update(chunk)
                    count += len(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            if _stat_key(before) != _stat_key(source.stat()):
                raise TransferError(f"Source changed during transfer: {source}")
            if count != row["bytes"] or digest.hexdigest() != row["sha256"]:
                raise TransferError(f"Source no longer matches the manifest: {source}")
            try:
                _publish_new(temporary, target)
            except FileExistsError:
                if _file_record(target, row["path"]) != row:
                    raise TransferError(f"Concurrent conflicting write: {target}")
            if _file_record(target, row["path"]) != row:
                raise TransferError(f"Copied file failed SHA256 verification: {target}")
            return "COPIED"
        finally:
            with contextlib.suppress(FileNotFoundError):
                _retry(temporary.unlink)
    return _retry(operation)


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise TransferError(f"Duplicate manifest JSON key: {key}")
        result[key] = value
    return result


def _read_manifest(bundle: Path):
    path = bundle / MANIFEST_NAME
    _safe_absolute(path)
    if not path.is_file() or path.stat().st_size > MAX_MANIFEST_BYTES:
        raise TransferError("Manifest missing or over the permitted size.")
    try:
        with path.open("rb") as stream:
            encoded = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(encoded) > MAX_MANIFEST_BYTES:
            raise TransferError("Manifest size limit exceeded.")
        value = json.loads(encoded.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise TransferError("Manifest is not valid bounded UTF-8 JSON.") from exc
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise TransferError("Unsupported transfer manifest schema.")
    if value.get("dataset") != DATASET or value.get("project") != PROJECT:
        raise TransferError("This is not an EWELD jeet-eweld handoff bundle.")
    _normalize_remote(value.get("expected_remote"))
    source_git = value.get("source_git")
    if (not isinstance(source_git, dict) or source_git.get("status") != "GIT_WORKTREE"
            or source_git.get("dirty") is not False
            or not isinstance(source_git.get("head"), str)
            or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", source_git["head"])):
        raise TransferError("Manifest must identify one clean committed source HEAD.")
    _normalize_remote(source_git.get("origin"))
    _normalize_remote(source_git.get("expected_remote"))
    if type(value.get("include_prepared")) is not bool:
        raise TransferError("Invalid include_prepared flag.")
    files = value.get("files")
    if not isinstance(files, list) or not files or len(files) > MAX_FILES:
        raise TransferError("Invalid file list or transfer file-count limit exceeded.")
    seen, prefixes, spellings, total = set(), set(), {}, 0
    for row in files:
        if not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}:
            raise TransferError("Invalid file-record fields.")
        parts = _allowed_path(row["path"]).parts
        folded = row["path"].casefold()
        for i in range(1, len(parts) + 1):
            prefix = "/".join(parts[:i])
            prior = spellings.setdefault(prefix.casefold(), prefix)
            if prior != prefix:
                raise TransferError("Case-insensitive file/directory spelling collision in manifest.")
        if folded in seen or folded in prefixes:
            raise TransferError("Duplicate or file/directory path collision in manifest.")
        for i in range(1, len(parts)):
            parent = "/".join(parts[:i]).casefold()
            if parent in seen:
                raise TransferError("File/directory collision in manifest.")
            prefixes.add(parent)
        seen.add(folded)
        if type(row["bytes"]) is not int or not 0 <= row["bytes"] <= MAX_TOTAL_BYTES:
            raise TransferError("Invalid file byte count.")
        if not isinstance(row["sha256"], str) or not SHA_RE.fullmatch(row["sha256"]):
            raise TransferError("Invalid file SHA256.")
        if not value["include_prepared"] and folded.startswith("eweld/cache/"):
            raise TransferError("Manifest includes preparation despite include_prepared=false.")
        total += row["bytes"]
        if total > MAX_TOTAL_BYTES:
            raise TransferError("Transfer total byte-count limit exceeded.")
    if type(value.get("file_count")) is not int or value["file_count"] != len(files):
        raise TransferError("Manifest file_count mismatch.")
    if type(value.get("total_bytes")) is not int or value["total_bytes"] != total:
        raise TransferError("Manifest total_bytes mismatch.")
    if files != sorted(files, key=lambda row: row["path"]):
        raise TransferError("Manifest file records must be sorted by relative path.")
    source_paths = [row["path"] for row in files if _source_path(row["path"])]
    if not source_paths or source_git.get("tracked_paths") != source_paths:
        raise TransferError("Manifest source records do not exactly match its tracked Git source list.")
    return value, hashlib.sha256(encoded).hexdigest()


def _verify_unlocked(bundle: Path):
    _check_bundle_layout(bundle)
    manifest, manifest_sha = _read_manifest(bundle)
    actual = _collect(bundle / "payload", manifest["include_prepared"], payload=True)
    if actual != manifest["files"]:
        raise TransferError("Bundle payload file list, sizes or SHA256 differ from the manifest.")
    return {
        "status": "VERIFIED", "bundle_root": str(bundle), "schema": SCHEMA,
        "dataset": DATASET, "project": PROJECT, "expected_remote": EXPECTED_REMOTE,
        "manifest_sha256": manifest_sha, "file_count": manifest["file_count"],
        "total_bytes": manifest["total_bytes"], "include_prepared": manifest["include_prepared"],
        "source_git": manifest.get("source_git"), "limitations": LIMITATIONS,
    }


def verify(bundle_root: Path) -> dict:
    """Read every payload byte and verify exact paths, sizes and SHA256."""
    bundle = _safe_absolute(bundle_root)
    with _FileLock(bundle / BUNDLE_LOCK, create=False):
        return _verify_unlocked(bundle)


def pack(root: Path, destination: Path, include_prepared: bool = False) -> dict:
    """Seal an inactive, committed EWELD snapshot in a disjoint folder.

    Existing equal-hash files resume. Different files are never overwritten.
    Only the local operation lock may be created inside the source workspace.
    Save/Push before Export so the other PC can obtain the exact source HEAD.
    """
    root, destination = _safe_absolute(root), _safe_absolute(destination)
    if type(include_prepared) is not bool:
        raise TransferError("include_prepared must be a boolean.")
    _disjoint(root, destination)
    _workspace_layout(root, require_inputs=True)
    source_git = _git_metadata(root)
    with _FileLock(root / ".local" / "WORK.lock", create=True) as source_lock:
        if _git_metadata(root) != source_git:
            raise TransferError("Git identity changed before the source lock was acquired.")
        records = _collect(root, include_prepared, source_git=source_git)
        _check_bundle_layout(destination, allow_temps=True)
        if (destination / MANIFEST_NAME).exists():
            with _FileLock(destination / BUNDLE_LOCK, create=False):
                existing, _ = _read_manifest(destination)
                if (existing["files"] != records or existing["include_prepared"] != include_prepared
                        or existing["source_git"] != source_git):
                    raise TransferError("A different completed transfer already occupies this destination.")
                if _collect(destination / "payload", include_prepared, payload=True, allow_temps=True) != records:
                    raise TransferError("Completed transfer payload no longer matches its manifest.")
                _clean_temps([destination, *(_safe_child(destination / "payload", row["path"]).parent
                                             for row in records)])
                if _git_metadata(root) != source_git or _collect(root, include_prepared, source_git=source_git) != records:
                    raise TransferError("Source changed during repeated transfer verification.")
                report = _verify_unlocked(destination)
                report.update(status="ALREADY_COMPLETE", copied_files=0, reused_files=len(records))
                return report
        existing_files = _collect(destination / "payload", include_prepared, payload=True, allow_temps=True)
        expected = {row["path"]: row for row in records}
        if any(expected.get(row["path"]) != row for row in existing_files):
            raise TransferError("Partial destination contains conflicting or unplanned files.")
        missing, same = _preflight_destination(destination / "payload", records)
        largest = max((row["bytes"] for row in missing), default=0)
        _space_check(destination, sum(row["bytes"] for row in missing) + largest + MAX_MANIFEST_BYTES)
        destination.mkdir(parents=True, exist_ok=True)
        with _FileLock(destination / BUNDLE_LOCK, create=True):
            _check_bundle_layout(destination, allow_temps=True)
            # Recheck unexpected files after acquiring the exclusive bundle lock.
            existing_files = _collect(destination / "payload", include_prepared, payload=True, allow_temps=True)
            if any(expected.get(row["path"]) != row for row in existing_files):
                raise TransferError("Partial destination changed after preflight.")
            missing, same = _preflight_destination(destination / "payload", records)
            _clean_temps([destination, *(_safe_child(destination / "payload", row["path"]).parent
                                         for row in records)])
            for row in missing:
                _copy_new(_safe_child(root, row["path"]), destination / "payload", row)
            # Any changed source leaves only an unsealed, resumable folder.
            if _git_metadata(root) != source_git or _collect(root, include_prepared, source_git=source_git) != records:
                raise TransferError("Source Git/data identity changed during transfer; bundle was not sealed.")
            if _collect(destination / "payload", include_prepared, payload=True) != records:
                raise TransferError("Copied payload does not match the planned snapshot.")
            source_lock.validate()
            manifest = {
                "schema": SCHEMA, "dataset": DATASET, "project": PROJECT,
                "expected_remote": EXPECTED_REMOTE,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "include_prepared": include_prepared,
                "file_count": len(records), "total_bytes": sum(row["bytes"] for row in records),
                "source_git": source_git, "source_lock": "EXCLUSIVE_HELD",
                "limitations": LIMITATIONS, "files": records,
            }
            encoded = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
            if len(encoded) > MAX_MANIFEST_BYTES:
                raise TransferError("Generated manifest exceeded its size bound.")
            temporary = destination / f".jeet-transfer-{uuid.uuid4().hex}.tmp"
            try:
                with temporary.open("xb") as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
                _retry(lambda: _publish_new(temporary, destination / MANIFEST_NAME))
            finally:
                with contextlib.suppress(FileNotFoundError):
                    _retry(temporary.unlink)
            report = _verify_unlocked(destination)
            report.update(status="PACKED_VERIFIED", copied_files=len(missing), reused_files=len(same))
        return report


def _check_receiving_source(root: Path, manifest: dict) -> dict:
    _workspace_layout(root)
    target_git = _git_metadata(root)
    if target_git["head"] != manifest["source_git"]["head"]:
        raise TransferError("Receiving HEAD differs from the handoff HEAD. Pull/check out the exact EWELD commit before Import.")
    source_records = [row for row in manifest["files"] if _source_path(row["path"])]
    if target_git["tracked_paths"] != [row["path"] for row in source_records]:
        raise TransferError("Receiving tracked source list differs from the bundle.")
    for row in source_records:
        if _file_record(_safe_child(root, row["path"]), row["path"]) != row:
            raise TransferError(f"Receiving committed source bytes differ: {row['path']}. Source is never overwritten by Import.")
    return target_git


def restore(bundle_root: Path, root: Path) -> dict:
    """Import data only into a clean EWELD clone at the exact source HEAD.

    Before any destination writes: verify bundle, repository identity, clean
    HEAD, committed source bytes, all data conflicts and available disk space.
    """
    bundle, root = _safe_absolute(bundle_root), _safe_absolute(root)
    _disjoint(root, bundle)
    with _FileLock(bundle / BUNDLE_LOCK, create=False):
        verified = _verify_unlocked(bundle)
        manifest, current_manifest_sha = _read_manifest(bundle)
        if current_manifest_sha != verified["manifest_sha256"]:
            raise TransferError("The transfer manifest changed after verification.")
        target_git = _check_receiving_source(root, manifest)
        records = [row for row in manifest["files"] if _data_path(row["path"])]
        missing, same = _preflight_destination(root, records)
        largest = max((row["bytes"] for row in missing), default=0)
        _space_check(root, sum(row["bytes"] for row in missing) + largest)
        with _FileLock(root / ".local" / "WORK.lock", create=True):
            if _check_receiving_source(root, manifest) != target_git:
                raise TransferError("Receiving repository changed while the lock was acquired.")
            missing, same = _preflight_destination(root, records)
            _clean_temps(_safe_child(root, row["path"]).parent for row in records)
            for row in missing:
                _copy_new(_safe_child(bundle / "payload", row["path"]), root, row)
            for row in records:
                if _file_record(_safe_child(root, row["path"]), row["path"]) != row:
                    raise TransferError(f"Restored file failed final verification: {row['path']}")
            if _read_manifest(bundle)[1] != verified["manifest_sha256"]:
                raise TransferError("The transfer manifest changed during restore.")
            if _check_receiving_source(root, manifest) != target_git:
                raise TransferError("Receiving repository changed during restore; data is not accepted as a completed handoff.")
        verified.update(status="RESTORED_VERIFIED", target_root=str(root),
                        copied_files=len(missing), reused_files=len(same),
                        verified_source_files=len(manifest["source_git"]["tracked_paths"]),
                        target_git=target_git)
        return verified
