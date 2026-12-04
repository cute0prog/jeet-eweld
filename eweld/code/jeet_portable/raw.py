"""Fresh, content-addressed EWELD manufacturing preparation.

Public functions accept the repository root (normally ``D:\\jeet_eweld``).
Inventory is read-only. Preparation writes ``eweld/cache`` and its current
pointer in ``.local`` while preserving vendored B2 data/partition semantics.
It does not train or predict; the caller records reports in ``eweld/results``.
"""
from __future__ import annotations

import codecs
import contextlib
import csv
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import sys
import uuid
import zipfile

from .common import (
    PortableError, assert_no_reparse, atomic_csv, atomic_json, atomic_npz,
    fingerprint, log, retry_io, sha256_file,
)


SCHEMA = "JEET_EWELD_FRESH_RAW_V2"
NORMALIZER = "C_CSV_BYTE_PRESERVING_ZIP_STORED_V1"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DIRECTORY_CANDIDATES = (
    "eweld/inputs/EWELD/Electricity Consumption/C",
    "eweld/inputs/Electricity Consumption/C",
    "eweld/inputs/C",
)
ARCHIVE_CANDIDATES = (
    "eweld/inputs/EWELD.zip",
    "eweld/inputs/EWELD/EWELD.zip",
)
ARCHIVE_PREFIXES = (
    ("C",),
    ("Electricity Consumption", "C"),
    ("EWELD", "Electricity Consumption", "C"),
)
CHUNK = 1024 * 1024
SAMPLE_BYTES = 64 * 1024
UID_RE = re.compile(r"U(?:0|[1-9][0-9]*)\Z")
RESERVED_RE = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", re.I)
DATA_SCOPE = {
    "sector": "C_manufacturing",
    "train": ["2018-01-01", "2020-01-01"],
    "monitor": ["2020-01-01", "2020-07-01"],
    "selection": ["2020-07-01", "2021-01-01"],
    "test_cache": ["2021-01-01", "2022-01-01"],
    "history_hours": 504,
    "horizon_hours": 24,
    "neural_fit_performed": False,
    "prediction_performed": False,
    "test_error_calculated": False,
    "reads_2021_raw_during_preparation": True,
    "test_access_purpose": "mechanical_cache_and_quality_window_count_diagnostics_only",
    "cluster_rule": "K5_then_K3_then_K2_first_all_cluster_counts_at_least_20",
}


class RawError(PortableError):
    """Raw discovery, byte integrity or preparation identity failed closed."""


def _root(value):
    result = assert_no_reparse(value)
    if not result.is_dir():
        raise RawError(f"Workspace root does not exist: {result}")
    return result


def _relative(root, path):
    return Path(path).relative_to(root).as_posix()


def _path_parts(value, *, directory=False):
    """Validate lexical ZIP/relative names without ever extracting them."""
    if not isinstance(value, str) or not value or len(value) > 2048:
        raise RawError("Empty or excessively long raw member path.")
    if directory and value.endswith("/"):
        value = value[:-1]
    if ("\\" in value or ":" in value or any(ord(c) < 32 for c in value)
            or PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()):
        raise RawError(f"Unsafe raw member path: {value!r}")
    pieces = tuple(value.split("/"))
    if any(p in {"", ".", ".."} or p.endswith((" ", ".")) or RESERVED_RE.match(p)
           for p in pieces):
        raise RawError(f"Nonportable raw member path: {value!r}")
    return pieces


def _normalized_member(parts):
    # The original B2 reader takes parts[1] as the industry division.  Do not
    # flatten an unfamiliar tree and silently change that interpretation.
    if len(parts) != 3 or parts[0] != "C":
        raise RawError(f"Expected C/<division>/Uxxx.csv, got {'/'.join(parts)!r}")
    uid = Path(parts[-1]).stem
    if not UID_RE.fullmatch(uid) or Path(parts[-1]).suffix.lower() != ".csv":
        raise RawError(f"Invalid or noncanonical EWELD customer filename: {parts[-1]!r}")
    return f"C/{parts[1]}/{uid}.csv", uid


def _schema_sample(sample, label):
    try:
        decoder = codecs.getincrementaldecoder("utf-8-sig")()
        text = decoder.decode(sample, final=False)
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = next(reader)
    except (UnicodeError, csv.Error, StopIteration) as exc:
        raise RawError(f"Cannot read UTF-8 CSV header in {label}: {exc}") from exc
    if len(header) != len(set(header)) or not {"Time", "Value"}.issubset(header):
        raise RawError(f"CSV requires distinct Time and Value columns: {label}; header={header!r}")
    # The full B2 parser reports malformed timestamps/nonfinite values.  This
    # header check must not substitute an invented row-cleaning policy.
    sampled_rows = 0
    try:
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                # A final, truncated sample line is not evidence of a bad CSV.
                break
            sampled_rows += 1
            if sampled_rows >= 5:
                break
    except csv.Error:
        pass
    return {"columns": header, "sampled_initial_rows": sampled_rows,
            "full_row_validation": "deferred_to_unchanged_B2_parser"}


def _hash_stream(stream):
    digest, size, prefix = hashlib.sha256(), 0, bytearray()
    while True:
        block = stream.read(CHUNK)
        if not block:
            break
        digest.update(block)
        size += len(block)
        if len(prefix) < SAMPLE_BYTES:
            prefix.extend(block[:SAMPLE_BYTES - len(prefix)])
    return digest.hexdigest(), size, bytes(prefix)


def _walk_directory(folder):
    """Walk only the selected C subtree, rejecting links and case aliases."""
    files, aliases = [], {}
    for current, directories, names in os.walk(folder, followlinks=False):
        directories.sort()
        names.sort()
        for name in directories + names:
            path = assert_no_reparse(Path(current) / name)
            relative = path.relative_to(folder).as_posix()
            _path_parts(relative)
            folded = relative.casefold()
            if folded in aliases:
                raise RawError(f"Case-colliding raw paths: {aliases[folded]!r}, {relative!r}")
            aliases[folded] = relative
            mode = path.lstat().st_mode
            if not stat.S_ISDIR(mode) and not stat.S_ISREG(mode):
                raise RawError(f"Only regular raw files/directories are supported: {path}")
            if stat.S_ISREG(mode):
                files.append(path)
    return sorted(files, key=lambda p: p.relative_to(folder).as_posix())


def _directory_inventory(root, folder):
    members, tree = [], []
    for i, path in enumerate(_walk_directory(folder), 1):
        checksum = sha256_file(path)
        size = path.stat().st_size
        source_relative = _relative(root, path)
        tree.append({"path": source_relative, "bytes": size, "sha256": checksum})
        if path.suffix.lower() != ".csv":
            continue
        normalized, uid = _normalized_member(("C", *_path_parts(path.relative_to(folder).as_posix())))
        with retry_io(lambda: path.open("rb")) as stream:
            schema = _schema_sample(stream.read(SAMPLE_BYTES), source_relative)
        members.append({"normalized_member": normalized, "unique_id": uid,
                        "source_relative_path": source_relative, "bytes": size,
                        "sha256": checksum, "schema_sample": schema})
        if len(members) % 25 == 0:
            log(f"Raw inventory: hashed {len(members)} manufacturing CSV files")
    source = {"kind": "directory", "relative_path": _relative(root, folder),
              "absolute_path": str(folder), "all_regular_files": len(tree),
              "all_regular_file_bytes": sum(x["bytes"] for x in tree),
              "tree_content_sha256": fingerprint([
                  {**x, "path": Path(x["path"]).relative_to(folder.relative_to(root)).as_posix()}
                  for x in tree])}
    return source, members, tree


def _zip_entries(archive):
    entries, seen = [], {}
    for info in archive.infolist():
        parts = _path_parts(info.filename, directory=info.is_dir())
        name = "/".join(parts)
        folded = name.casefold()
        if folded in seen:
            raise RawError(f"Duplicate/case-colliding ZIP members: {seen[folded]!r}, {name!r}")
        seen[folded] = name
        mode = info.external_attr >> 16
        if (stat.S_ISLNK(mode) or (info.external_attr & 0x400)
                or (mode & 0xF000 and not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)))):
            raise RawError(f"ZIP symlink/special member is not allowed: {name}")
        if info.flag_bits & 0x1:
            raise RawError(f"Encrypted ZIP members are not supported: {name}")
        entries.append((info, parts))
    # Reject case aliases in implicit parent directories as well as full names.
    parents = {}
    for _info, parts in entries:
        for end in range(1, len(parts) + 1):
            name = "/".join(parts[:end])
            old = parents.setdefault(name.casefold(), name)
            if old != name:
                raise RawError(f"Case-colliding ZIP directory names: {old!r}, {name!r}")
    selected, used_prefixes = [], set()
    for info, parts in entries:
        if info.is_dir() or not info.filename.lower().endswith(".csv"):
            continue
        for prefix in ARCHIVE_PREFIXES:
            if parts[:len(prefix)] == prefix:
                normalized, uid = _normalized_member(("C", *parts[len(prefix):]))
                selected.append((info, normalized, uid))
                used_prefixes.add(prefix)
                break
    if len(used_prefixes) > 1:
        raise RawError("ZIP contains multiple supported manufacturing roots; select a single source explicitly.")
    if not selected:
        raise RawError("No C/<division>/Uxxx.csv members under a supported EWELD ZIP prefix.")
    return sorted(selected, key=lambda item: item[1])


def _archive_inventory(root, path, archive_hash):
    members = []
    with zipfile.ZipFile(path) as archive:
        selected = _zip_entries(archive)
        for i, (entry, normalized, uid) in enumerate(selected, 1):
            with archive.open(entry, "r") as stream:
                checksum, size, prefix = _hash_stream(stream)
            if size != entry.file_size:
                raise RawError(f"Uncompressed ZIP size mismatch: {entry.filename}")
            members.append({"normalized_member": normalized, "unique_id": uid,
                            "source_relative_path": _relative(root, path),
                            "archive_member": entry.filename, "bytes": size,
                            "sha256": checksum, "zip_crc32": entry.CRC,
                            "schema_sample": _schema_sample(prefix, entry.filename)})
            if i % 25 == 0 or i == len(selected):
                log(f"Raw inventory: verified manufacturing ZIP CSV {i}/{len(selected)}")
    if sha256_file(path) != archive_hash:
        raise RawError("EWELD ZIP changed during inventory.")
    return {"kind": "zip", "relative_path": _relative(root, path),
            "absolute_path": str(path), "bytes": path.stat().st_size,
            "sha256": archive_hash}, members, []


def _validate_members(members):
    if not members:
        raise RawError("The selected manufacturing folder contains no CSV customer files.")
    uids, names = {}, {}
    for record in members:
        uid = record["unique_id"]
        name = record["normalized_member"]
        if uid in uids:
            raise RawError(f"Duplicate manufacturing customer {uid}: {uids[uid]!r}, {name!r}")
        if name.casefold() in names:
            raise RawError(f"Duplicate normalized member: {name!r}")
        uids[uid], names[name.casefold()] = name, name


def inventory(root: Path) -> dict:
    """Hash finite known sources, preferring one expanded manufacturing tree."""
    root = _root(root)
    directories, archives = [], []
    for relative in DIRECTORY_CANDIDATES:
        path = assert_no_reparse(root / relative)
        if path.exists():
            if not path.is_dir():
                raise RawError(f"Expected directory: {path}")
            directories.append(path)
    for relative in ARCHIVE_CANDIDATES:
        path = assert_no_reparse(root / relative)
        if path.exists():
            if not path.is_file():
                raise RawError(f"Expected EWELD ZIP file: {path}")
            archives.append(path)
    if len(directories) > 1:
        raise RawError("Multiple expanded C roots exist; keep one of the documented source locations.")
    if not directories and len(archives) != 1:
        raise RawError("Expected one expanded C folder or one EWELD.zip at a documented location.")
    archives_seen = []
    for path in archives:
        log(f"Hashing original archive (read only): {_relative(root, path)}")
        archives_seen.append({"relative_path": _relative(root, path),
                              "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    if directories:
        source, members, tree = _directory_inventory(root, directories[0])
    else:
        source, members, tree = _archive_inventory(root, archives[0], archives_seen[0]["sha256"])
    members.sort(key=lambda x: x["normalized_member"])
    _validate_members(members)
    identity = {"normalizer": NORMALIZER, "members": [
        {key: row[key] for key in ("normalized_member", "bytes", "sha256")}
        for row in members]}
    log(f"Raw inventory complete: {len(members)} manufacturing CSV files; originals unchanged")
    return {"schema": SCHEMA, "status": "INVENTORY_READY", "source": source,
            "raw_content_fingerprint": fingerprint(identity), "content_identity": identity,
            "selected_customer_count": len(members),
            "total_selected_bytes": sum(row["bytes"] for row in members),
            "members": members, "archives_seen": archives_seen,
            "expanded_C_regular_file_inventory": tree,
            "protocol_scope": dict(DATA_SCOPE),
            "inventory_reads_2021_bytes_without_interpreting_values": True,
            "archive_C_crc_checked": source["kind"] == "zip",
            "archive_non_C_crc_checked": False,
            "raw_files_modified": False}


@contextlib.contextmanager
def _member_stream(root, record, archive):
    path = assert_no_reparse(root / record["source_relative_path"])
    if "archive_member" in record:
        with archive.open(record["archive_member"], "r") as stream:
            yield stream
    else:
        with retry_io(lambda: path.open("rb")) as stream:
            yield stream


def _normalize_archive(root, observed):
    """Create a deterministic, byte-preserving local derivative, never extract."""
    output = assert_no_reparse(root / "eweld/cache/input_archive")
    output.mkdir(parents=True, exist_ok=True)
    name = f"EWELD_C_{observed['raw_content_fingerprint'][:24]}"
    target = assert_no_reparse(output / (name + ".zip"))
    manifest_path = assert_no_reparse(output / (name + ".manifest.json"))
    temporary = output / (name + ".tmp." + uuid.uuid4().hex)
    source = observed["source"]
    source_path = assert_no_reparse(root / source["relative_path"])
    expected_names = {row["source_relative_path"] for row in observed["members"]}
    # One temporary uncompressed copy plus headroom; no guessed total experiment size.
    required = sum(row["bytes"] for row in observed["members"]) + 512 * 1024 * 1024
    if shutil.disk_usage(output).free < required:
        raise RawError(f"Insufficient free space for the normalized archive: need at least {required} bytes now.")
    try:
        with contextlib.ExitStack() as stack:
            source_archive = stack.enter_context(zipfile.ZipFile(source_path)) if source["kind"] == "zip" else None
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                archive.comment = b""
                for i, row in enumerate(observed["members"], 1):
                    info = zipfile.ZipInfo(row["normalized_member"], date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_STORED
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | 0o644) << 16
                    info.internal_attr = 0
                    info.comment, info.extra = b"", b""
                    digest, size = hashlib.sha256(), 0
                    with _member_stream(root, row, source_archive) as src:
                        with archive.open(info, "w", force_zip64=True) as dst:
                            while True:
                                block = src.read(CHUNK)
                                if not block:
                                    break
                                dst.write(block)
                                digest.update(block)
                                size += len(block)
                    if size != row["bytes"] or digest.hexdigest() != row["sha256"]:
                        raise RawError(f"Raw member changed after inventory: {row['normalized_member']}")
                    if i % 25 == 0 or i == len(observed["members"]):
                        log(f"Byte-preserving normalized archive: {i}/{len(observed['members'])} CSV files")
        if source["kind"] == "zip":
            if sha256_file(source_path) != source["sha256"]:
                raise RawError("Original archive changed while normalizing.")
        else:
            actual_names = {_relative(root, p) for p in _walk_directory(source_path) if p.suffix.lower() == ".csv"}
            if actual_names != expected_names:
                raise RawError("Manufacturing CSV file set changed while normalizing.")
        # Flush before atomic publication; the file is closed before replacement
        # so Windows antivirus sharing denial can be retried safely.
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        checksum = sha256_file(temporary)
        if target.exists():
            if sha256_file(target) != checksum:
                raise RawError(f"Existing normalized archive differs; preserve it for review: {target}")
            retry_io(temporary.unlink)
            reused = True
        else:
            retry_io(lambda: os.replace(temporary, target))
            if sha256_file(target) != checksum:
                raise RawError("Normalized ZIP readback SHA256 differs.")
            reused = False
        report = {"schema": SCHEMA, "normalizer": NORMALIZER,
                  "raw_content_fingerprint": observed["raw_content_fingerprint"],
                  "normalized_archive_relative_path": _relative(root, target),
                  "normalized_archive_sha256": checksum,
                  "normalized_archive_bytes": target.stat().st_size,
                  "normalized_manifest_relative_path": _relative(root, manifest_path),
                  "archive_reused_exact_bytes": reused,
                  "raw_provenance": observed, "raw_files_modified": False}
        if manifest_path.exists():
            # Preserve first-creation provenance across machines. Current-call
            # reuse/path details still appear in the CLI's immutable REPORT.
            original = json.loads(retry_io(lambda: manifest_path.read_text(encoding="utf-8-sig")))
            for key in ("raw_content_fingerprint", "normalized_archive_sha256", "normalized_archive_bytes"):
                if original.get(key) != report[key]:
                    raise RawError(f"Existing normalized manifest identity differs: {manifest_path}")
        else:
            atomic_json(manifest_path, report)
        return target, report
    finally:
        if temporary.exists():
            try:
                retry_io(temporary.unlink)
            except OSError:
                log(f"Temporary normalized archive retained after locked cleanup: {temporary}")


def _load_backend():
    vendor = assert_no_reparse(PACKAGE_ROOT / "code/vendor")
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    preparation = importlib.import_module("eweld_b2.preparation")
    partitions = importlib.import_module("eweld_b2.partitions")
    for module in (preparation, partitions):
        actual = Path(module.__file__).resolve()
        if actual.parent != vendor / "eweld_b2":
            raise RawError(f"Unexpected preparation backend import origin: {actual}")
    return preparation, partitions


def _runtime_versions():
    return {name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn")}


@contextlib.contextmanager
def _atomic_backend(preparation, partitions):
    replacements = {"atomic_json": atomic_json, "atomic_csv": atomic_csv,
                    "atomic_npz": atomic_npz}
    original = []
    try:
        for module in (preparation, partitions):
            for name, replacement in replacements.items():
                if hasattr(module, name):
                    original.append((module, name, getattr(module, name)))
                    setattr(module, name, replacement)
        yield
    finally:
        for module, name, value in reversed(original):
            setattr(module, name, value)


def _progress(event):
    stage = event.get("stage", "preparation")
    if stage == "preparation":
        log(f"B2 raw preparation: {event.get('processed_manufacturing_files')}/"
            f"{event.get('total_manufacturing_files')} customers; {event.get('customer', '')}")
    elif stage == "partition_candidate":
        log(f"Training W168 partition K{event.get('k')}: sizes={event.get('cluster_sizes')}; "
            f"min20_pass={event.get('min_size_passed')}")
    else:
        log(f"B2 {stage}: seed={event.get('seed', '')}")


def prepare(root: Path) -> dict:
    """Run fresh ETL/partition without old results, fitting or prediction.

    The caller supplies the workspace lock and environment gate.  A successful
    file build can still be DATA_REVIEW_REQUIRED or STRUCTURE_BLOCKED; neither
    status is authority to start a final experiment.
    """
    root = _root(root)
    observed = inventory(root)
    normalized, archive_report = _normalize_archive(root, observed)
    preparation, partitions = _load_backend()
    implementations = {
        "portable_raw.py": sha256_file(__file__),
        "portable_common.py": sha256_file(Path(__file__).with_name("common.py")),
        "eweld_b2/preparation.py": sha256_file(preparation.__file__),
        "eweld_b2/partitions.py": sha256_file(partitions.__file__),
    }
    identity = {"schema": SCHEMA,
                "raw_content_fingerprint": observed["raw_content_fingerprint"],
                "normalized_archive_sha256": archive_report["normalized_archive_sha256"],
                "normalizer": NORMALIZER, "implementations": implementations,
                "runtime": _runtime_versions(), "scope": dict(DATA_SCOPE)}
    portable_fingerprint = fingerprint(identity)
    run = assert_no_reparse(root / "eweld/cache/preparation" / portable_fingerprint[:24])
    run.mkdir(parents=True, exist_ok=True)
    identity_path = run / "PORTABLE_PREPARATION_IDENTITY.json"
    if identity_path.exists():
        old = json.loads(retry_io(lambda: identity_path.read_text(encoding="utf-8-sig")))
        if old.get("portable_preparation_fingerprint") != portable_fingerprint:
            raise RawError("Another full preparation identity occupies the selected output directory.")
    atomic_json(identity_path, {"portable_preparation_fingerprint": portable_fingerprint, **identity})
    protocol = {"data": {
        "expected_zip_sha256": archive_report["normalized_archive_sha256"],
        "expected_zip_bytes": archive_report["normalized_archive_bytes"],
    }}
    with _atomic_backend(preparation, partitions):
        prepared = preparation.prepare_data(normalized, run, protocol=protocol, progress=_progress)
        if prepared.get("status") != "COMPLETE":
            raise RawError(f"Raw preparation did not complete: {prepared.get('status')}")
        partition = partitions.prepare_partitions(run, progress=_progress)
    if partition.get("status") == "STRUCTURE_BLOCKED":
        status = "STRUCTURE_BLOCKED"
    elif partition.get("status") != "READY":
        raise RawError(f"Unexpected partition state: {partition.get('status')}")
    elif prepared.get("b1_mismatches"):
        status = "DATA_REVIEW_REQUIRED"
    else:
        status = "PREPARATION_READY"
    result = {
        "schema": SCHEMA, "status": status,
        "scope": "RAW_ETL_AND_TRAINING_W168_STRUCTURE_ONLY",
        "portable_preparation_fingerprint": portable_fingerprint,
        "raw_content_fingerprint": observed["raw_content_fingerprint"],
        "preparation_relative_path": _relative(root, run / "preparation"),
        "preparation_fingerprint": prepared.get("preparation_fingerprint"),
        "cohort_fingerprint": prepared.get("cohort_fingerprint"),
        "partition_relative_path": _relative(root, run / "preparation/partition"),
        "partition_fingerprint": partition.get("partition_fingerprint"),
        "partition_status": partition.get("status"),
        "selected_k": partition.get("selected_k"),
        "cluster_sizes": partition.get("cluster_sizes", {}),
        "b1_mismatches": prepared.get("b1_mismatches", []),
        "b1_reconciliation": prepared.get("b1_reconciliation", {}),
        "actual_counts": prepared.get("actual", {}),
        "reused_complete_preparation": prepared.get("reused_complete_preparation", False),
        "reused_complete_partition": partition.get("reused_complete_partition", False),
        "normalized_archive_relative_path": archive_report["normalized_archive_relative_path"],
        "normalized_archive_sha256": archive_report["normalized_archive_sha256"],
        "normalized_archive_bytes": archive_report["normalized_archive_bytes"],
        "normalized_manifest_relative_path": archive_report["normalized_manifest_relative_path"],
        "original_source_kind": observed["source"]["kind"],
        "source_identity_is_new_local_archive_not_prior_B1_zip": True,
        "data_and_structure_ready": status == "PREPARATION_READY",
        "all_model_end_to_end_validated": False,
        "formal_experiment_authorized_by_this_report": False,
        "protocol_scope": dict(DATA_SCOPE),
        "raw_files_modified": False,
    }
    summary_path = run / "PORTABLE_PREPARATION_SUMMARY.json"
    if summary_path.exists():
        original = json.loads(retry_io(lambda: summary_path.read_text(encoding="utf-8-sig")))
        if original.get("portable_preparation_fingerprint") != portable_fingerprint:
            raise RawError("Existing first-preparation summary identity differs.")
    else:
        atomic_json(summary_path, result)
    atomic_json(root / ".local/CURRENT_PREPARATION.json", result)
    log(f"Fresh preparation finished: {status}; selected K={result['selected_k']}")
    return result
