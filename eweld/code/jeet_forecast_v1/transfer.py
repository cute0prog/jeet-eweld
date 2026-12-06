"""Opaque, ZIP64 transfer of one frozen EWELD forecast run.

No model is loaded, no cache is interpreted as training data, and verify never
extracts or overwrites a receiving workspace. The caller holds the EWELD
workspace write lock while packing. This module deliberately does not reuse the
old jeet_portable.transfer pack entry point: that operation selects all input and
result trees, while this bundle selects one preparation and one forecast run.
"""
from __future__ import annotations

import datetime as dt
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import time
import uuid
import zipfile

SCHEMA = "JEET_EWELD_K3_8MODEL_TRANSFER_V1"
MANIFEST = "TRANSFER_MANIFEST.json"
CHUNK = 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_FILES = 500_000
MAX_TOTAL_BYTES = (1 << 63) - 1
RUN_PREFIX = "eweld/results/forecast_k3_8model_v1/runs/"
TECH_PREFIX = "eweld/results/forecast_k3_8model_v1/technical/"
AREA_PREFIX = "eweld/results/forecast_k3_8model_v1/"
SETTINGS_PREFIX = ".local/FORECAST_K3_8MODEL_SETTINGS_"
PREP_PREFIX = "eweld/cache/preparation/"
SOURCE_TREES = ("tools", "eweld/code", "eweld/scripts", "eweld/configs", "eweld/environment", "eweld/docs", "eweld/tests")
SOURCE_FILES = frozenset({
    ".gitignore", ".gitattributes", "README.md", "README_KO.md", "LICENSE", "LICENSE.txt",
    "eweld/.gitattributes", "eweld/README.md", "eweld/README_KO.md", "eweld/SOURCE_PROVENANCE.json",
})
SOURCE_SUFFIXES = frozenset({".py", ".ps1", ".json", ".txt", ".md", ".csv", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".html", ".png", ".svg"})
POINTER_PREP = ".local/CURRENT_PREPARATION.json"
POINTER_RUN = ".local/FORECAST_K3_8MODEL_CURRENT.json"
EXCLUDED_PARTS = frozenset({
    ".git", ".venv", ".venv_paper310", "venv", "env", "envs", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".env", "vea", "jeet_vea",
})
RESERVED = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", re.I)
SHA = re.compile(r"^[a-f0-9]{64}$")
REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")


class TransferError(RuntimeError):
    pass


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _archive_json(archive, name):
    if archive.getinfo(name).file_size > MAX_MANIFEST_BYTES:
        raise TransferError(f"Transfer JSON member is too large: {name}")
    return json.loads(archive.read(name).decode("utf-8-sig"))


def _read_json(path):
    if path.stat().st_size > MAX_MANIFEST_BYTES:
        raise TransferError(f"JSON is too large for transfer metadata: {path}")
    with path.open(encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TransferError(f"JSON object required: {path}")
    return value


def _path_collisions(names):
    """Catch case aliases and file/directory collisions before Windows restore."""
    spellings = {}
    kinds = {}
    for name in names:
        parts = name.split("/")
        for index in range(1, len(parts) + 1):
            prefix = "/".join(parts[:index])
            folded = prefix.casefold()
            kind = "file" if index == len(parts) else "directory"
            if folded in spellings and spellings[folded] != prefix:
                raise TransferError(f"Case-colliding path component: {prefix}")
            if folded in kinds and kinds[folded] != kind:
                raise TransferError(f"File/directory path collision: {prefix}")
            spellings[folded], kinds[folded] = prefix, kind


def _is_link(path):
    try:
        s = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(s.st_mode) or bool(getattr(s, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _absolute(path):
    if not os.path.isabs(os.fspath(path)):
        raise TransferError("Transfer paths must be absolute.")
    result = Path(os.path.abspath(os.fspath(path)))
    for item in [*reversed(result.parents), result]:
        if _is_link(item):
            raise TransferError(f"Symlink/junction is not accepted: {item}")
    return result


def _relative(value):
    if not isinstance(value, str) or not value or len(value) > 2048:
        raise TransferError("Invalid relative transfer path.")
    if "\\" in value or any(c in '<>:"|?*' or ord(c) < 32 for c in value):
        raise TransferError(f"Unsafe path: {value!r}")
    parts = value.split("/")
    if PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute() or len(parts) > 128:
        raise TransferError(f"Absolute or excessively nested path: {value!r}")
    if any(p in {"", ".", ".."} or p.endswith((" ", ".")) or RESERVED.match(p) for p in parts):
        raise TransferError(f"Nonportable relative path: {value!r}")
    if any(p.casefold() in EXCLUDED_PARTS for p in parts):
        raise TransferError(f"Excluded path: {value!r}")
    return value


def _under_root(root, path):
    path = _absolute(path)
    try:
        return _relative(path.relative_to(root).as_posix())
    except ValueError as exc:
        raise TransferError(f"Selected transfer path is outside EWELD: {path}") from exc


def _disjoint(root, destination):
    first = os.path.normcase(str(root))
    second = os.path.normcase(str(destination))
    try:
        common = os.path.commonpath([first, second])
    except ValueError:
        return
    if common in {first, second}:
        raise TransferError("Transfer destination and EWELD workspace must be disjoint directories.")


def _stat_key(value):
    return value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_dev, value.st_ino


def _sha(path):
    digest = hashlib.sha256()
    before = path.stat()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    if _stat_key(before) != _stat_key(path.stat()):
        raise TransferError(f"File changed during hashing: {path}")
    return digest.hexdigest()


def _excluded_name(name):
    folded = name.casefold()
    return (folded in EXCLUDED_PARTS or folded in {"machine.json", "local.json", "work.lock", "active_operation.json"}
            or folded.endswith((".pyc", ".pyo")) or ".tmp." in folded or ".install_" in folded
            or folded.endswith((".tmp", ".part", ".partial")))


def _frozen_pointer_name(contract):
    revision = contract.get("revision")
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise TransferError("Frozen execution contract has no valid portable revision.")
    return AREA_PREFIX + "FROZEN_" + revision + ".json"


def _check_frozen_pointer(contract, pointer, contract_sha, run_relative, tech_relative):
    if contract.get("schema") != "JEET_EWELD8_FROZEN_EXECUTION_V1" or contract.get("status") != "FROZEN_BEFORE_TEST":
        raise TransferError("Transfer requires the current frozen execution contract schema/status.")
    expected = {
        "run_relative_path":run_relative, "revision":contract["revision"],
        "execution_fingerprint":contract.get("execution_fingerprint"),
        "technical_evidence_relative_path":tech_relative,
        "contract_sha256":contract_sha,
    }
    if not isinstance(pointer, dict) or any(pointer.get(k) != v for k, v in expected.items()):
        raise TransferError("Immutable FROZEN revision pointer does not match the selected contract/run.")
    if contract.get("run_relative_path") != run_relative:
        raise TransferError("Frozen contract selects a different run directory.")
    if not isinstance(expected["execution_fingerprint"], str) or not SHA.fullmatch(expected["execution_fingerprint"]):
        raise TransferError("Frozen contract execution fingerprint is invalid.")


def _check_resume_sources_and_settings(contract, prep_pointer, read_json, identities, override_relative):
    """Bind portable resume inputs to the exact frozen source and draft identity."""
    from .protocol import canonical_digest, validate_settings
    source = contract.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("files"), list):
        raise TransferError("Frozen source manifest is missing from the execution contract.")
    if source.get("fingerprint") != canonical_digest({k:v for k,v in source.items() if k != "fingerprint"}):
        raise TransferError("Frozen source manifest fingerprint is inconsistent.")
    declared = set()
    for row in source["files"]:
        relative = "eweld/code/jeet_forecast_v1/" + _relative(row.get("path"))
        if relative in declared:
            raise TransferError("Frozen source manifest repeats a module file.")
        declared.add(relative)
        if identities.get(relative) != {"sha256":row.get("sha256"), "bytes":row.get("bytes")}:
            raise TransferError("Packaged forecast source differs from frozen source: " + relative)
    actual = {name for name in identities if name.startswith("eweld/code/jeet_forecast_v1/")
              and PurePosixPath(name).suffix.lower() in {".py", ".json"}}
    if declared != actual:
        raise TransferError("Packaged forecast module file set differs from frozen source.")
    shared = source.get("shared_operational_source")
    if not isinstance(shared, dict) or "jeet_portable/common.py" not in shared:
        raise TransferError("Frozen shared operational source identity is absent.")
    for relative, expected in shared.items():
        name = "eweld/code/" + _relative(relative)
        if identities.get(name) != expected:
            raise TransferError("Packaged shared operational source differs from frozen source: " + name)
    config = "eweld/configs/forecast_k3_8model_v1/"
    original = source.get("original_source_manifest_sha256")
    if original and identities.get(config+"ORIGINAL_SOURCE_MANIFEST.json", {}).get("sha256") != original:
        raise TransferError("Packaged original source manifest differs from frozen identity.")
    for name, expected in source.get("authority_sha256", {}).items():
        name = _relative(name)
        if "/" in name or identities.get(config+"authority/"+name, {}).get("sha256") != expected:
            raise TransferError("Packaged Master authority differs from frozen identity.")
    keys = ("preparation_fingerprint", "cohort_fingerprint", "partition_fingerprint", "portable_preparation_fingerprint")
    preparation_identity = {key:prep_pointer.get(key) for key in keys}
    if contract.get("preparation_identity") != preparation_identity:
        raise TransferError("Selected preparation pointer identities differ from the frozen run.")
    settings_file = override_relative or config+"EXECUTION_CONTRACT_TEMPLATE.json"
    settings = validate_settings(read_json(settings_file))
    expected_draft = canonical_digest({"settings":settings, "source":source,
                                      "preparation_identity":preparation_identity})
    if expected_draft != contract.get("draft_fingerprint"):
        raise TransferError("Packaged revision settings cannot reconstruct the frozen draft identity.")


def _walk(root, directory, source):
    _absolute(directory)
    if not directory.is_dir():
        raise TransferError(f"Transfer directory missing: {directory}")
    for current, dirs, files in os.walk(directory, followlinks=False):
        current = Path(current)
        kept = []
        for name in sorted(dirs, key=str.casefold):
            if _excluded_name(name):
                continue
            child = current / name
            if _is_link(child):
                raise TransferError(f"Symlink/junction encountered: {child}")
            kept.append(name)
        dirs[:] = kept
        for name in sorted(files, key=str.casefold):
            if _excluded_name(name):
                continue
            child = current / name
            relative = _under_root(root, child)
            if not stat.S_ISREG(child.lstat().st_mode):
                raise TransferError(f"Only regular files can be packed: {child}")
            if source:
                if child.name not in {".gitattributes", ".gitignore"} and child.suffix.lower() not in SOURCE_SUFFIXES:
                    continue
                if re.fullmatch(r"U[0-9]+\.csv", child.name, re.I):
                    raise TransferError(f"Raw customer CSV cannot be a source artifact: {relative}")
            yield relative, child


def _selection(root, run_dir):
    if not root.is_dir() or not run_dir.is_dir():
        raise TransferError("Existing workspace and selected run directories are required.")
    run_relative = _under_root(root, run_dir)
    if not run_relative.startswith(RUN_PREFIX) or "/" in run_relative[len(RUN_PREFIX):]:
        raise TransferError("Only one direct child of the versioned forecast runs directory can be packed.")
    pointer_path = _absolute(root / POINTER_PREP)
    pointer = _read_json(pointer_path)
    prep_relative = _relative(pointer.get("preparation_relative_path"))
    if not prep_relative.startswith(PREP_PREFIX) or not prep_relative.endswith("/preparation"):
        raise TransferError("CURRENT_PREPARATION points outside the prepared EWELD cache.")
    prep_dir = _absolute(root / prep_relative)
    contract_path = _absolute(run_dir / "EXECUTION_CONTRACT.json")
    contract = _read_json(contract_path)
    frozen_relative = _frozen_pointer_name(contract)
    frozen_path = _absolute(root / frozen_relative)
    frozen_pointer = _read_json(frozen_path)
    tech_relative = contract.get("technical_evidence_relative_path")
    if tech_relative:
        tech_relative = _relative(tech_relative)
        if not tech_relative.startswith(TECH_PREFIX) or "/" in tech_relative[len(TECH_PREFIX):]:
            raise TransferError("Technical evidence reference must select one versioned technical directory.")
        tech_dir = _absolute(root / tech_relative)
        if not tech_dir.is_dir():
            raise TransferError("Frozen run technical evidence directory is missing.")
    else:
        tech_dir = None
    _check_frozen_pointer(contract, frozen_pointer, _sha(contract_path), run_relative, tech_relative)
    override_relative = SETTINGS_PREFIX + contract["revision"] + ".json"
    override_path = _absolute(root / override_relative)
    if not override_path.is_file():
        override_relative = None
    selected = {}

    def add(relative, path):
        _relative(relative)
        folded = relative.casefold()
        if folded in selected and selected[folded][0] != relative:
            raise TransferError(f"Case-colliding workspace files: {relative}")
        selected[folded] = (relative, path)

    for name in sorted(SOURCE_FILES):
        path = _absolute(root / name)
        if path.exists():
            if not path.is_file():
                raise TransferError(f"Source file path is not a file: {path}")
            add(name, path)
    for name in SOURCE_TREES:
        path = _absolute(root / name)
        if path.exists():
            for relative, child in _walk(root, path, True):
                add(relative, child)
    for directory in [prep_dir, run_dir] + ([tech_dir] if tech_dir else []):
        for relative, child in _walk(root, directory, False):
            add(relative, child)
    add(POINTER_PREP, pointer_path)
    add(frozen_relative, frozen_path)
    if override_relative:
        add(override_relative, override_path)
    run_pointer_policy = "ABSENT"
    run_pointer = _absolute(root / POINTER_RUN)
    if run_pointer.exists():
        current = _read_json(run_pointer)
        if current.get("run_relative_path") == run_relative:
            add(POINTER_RUN, run_pointer)
            run_pointer_policy = "INCLUDED_MATCHING_SELECTED_RUN"
        else:
            run_pointer_policy = "EXCLUDED_POINTER_TO_A_DIFFERENT_RUN"
    entries = sorted(selected.values(), key=lambda x: x[0])
    if not entries or len(entries) > MAX_FILES:
        raise TransferError("Unexpected transfer file count.")
    _path_collisions([relative for relative, _ in entries])
    identities = {relative:{"sha256":_sha(path), "bytes":path.stat().st_size} for relative,path in entries
                  if relative.startswith("eweld/code/") or relative.startswith("eweld/configs/forecast_k3_8model_v1/")}
    _check_resume_sources_and_settings(contract, pointer,
        lambda relative:_read_json(_absolute(root/relative)), identities, override_relative)
    return entries, {
        "run_relative_path":run_relative,
        "preparation_relative_path":prep_relative,
        "technical_evidence_relative_path":tech_relative,
        "frozen_revision_pointer_relative_path":frozen_relative,
        "revision_settings_override_relative_path":override_relative,
        "revision":contract["revision"],
        "execution_fingerprint":contract["execution_fingerprint"],
        "frozen_contract_sha256":frozen_pointer["contract_sha256"],
        "frozen_source_and_draft_identity_verified":True,
        "current_forecast_pointer_policy":run_pointer_policy,
        "preparation_fingerprint":pointer.get("preparation_fingerprint"),
        "portable_preparation_fingerprint":pointer.get("portable_preparation_fingerprint"),
        "cohort_fingerprint":pointer.get("cohort_fingerprint"),
        "partition_fingerprint":pointer.get("partition_fingerprint"),
    }


def _payload_allowed(relative, selection):
    _relative(relative)
    if relative in SOURCE_FILES or relative in {POINTER_PREP, POINTER_RUN,
            selection.get("frozen_revision_pointer_relative_path"), selection.get("revision_settings_override_relative_path")}:
        return True
    if any(relative.startswith(p + "/") for p in SOURCE_TREES):
        path = PurePosixPath(relative)
        return ((path.name in {".gitattributes", ".gitignore"} or path.suffix.lower() in SOURCE_SUFFIXES)
                and not re.fullmatch(r"U[0-9]+\.csv", path.name, re.I))
    prefixes = [selection["preparation_relative_path"], selection["run_relative_path"]]
    if selection.get("technical_evidence_relative_path"):
        prefixes.append(selection["technical_evidence_relative_path"])
    return any(relative.startswith(p + "/") for p in prefixes)


def pack_transfer(root, run_dir, destination):
    """Pack one run while the caller holds the EWELD workspace write lock."""
    started = time.monotonic()
    root, run_dir, destination = _absolute(root), _absolute(run_dir), _absolute(destination)
    _disjoint(root, destination)
    entries, selection = _selection(root, run_dir)
    total = sum(path.stat().st_size for _, path in entries)
    if total > MAX_TOTAL_BYTES:
        raise TransferError("Transfer size exceeds the supported bound.")
    destination.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination).free < total + 32 * 1024 * 1024:
        raise TransferError("Insufficient free space for the selected ZIP64 transfer and metadata.")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    bundle = destination / ("JEET_EWELD_K3_8MODEL_TRANSFER_" + run_id + ".zip")
    records = []
    created = False
    try:
        with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            created = True
            for index, (relative, path) in enumerate(entries, 1):
                _absolute(path)
                before = path.stat()
                if not stat.S_ISREG(before.st_mode):
                    raise TransferError(f"Regular file required: {relative}")
                name = "repository/" + relative
                digest, written = hashlib.sha256(), 0
                info = zipfile.ZipInfo.from_file(path, arcname=name, strict_timestamps=False)
                info.compress_type = zipfile.ZIP_STORED
                with path.open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
                    for chunk in iter(lambda: source.read(CHUNK), b""):
                        target.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
                if _stat_key(before) != _stat_key(path.stat()) or written != before.st_size:
                    raise TransferError(f"Source changed while packing: {relative}")
                records.append({"path":name, "size_bytes":written, "sha256":digest.hexdigest()})
                if index == 1 or index % 50 == 0 or index == len(entries):
                    print(f"TRANSFER packed {index}/{len(entries)} files", flush=True)
            manifest = {
                "schema":SCHEMA, "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
                "source_root":str(root), "selection":selection,
                "file_count":len(records), "total_uncompressed_bytes":sum(r["size_bytes"] for r in records),
                "caller_must_hold_workspace_lock":True,
                "opaque_test_cache_copy_only":True,
                "model_fit_or_prediction_performed":False,
                "excluded":["raw input files", "normalized raw archive", "virtual environments", "Git metadata", "machine-specific .local state except selected pointers", "other datasets", "unselected forecast and historical result trees"],
                "limitations":["File integrity does not certify cross-GPU numerical identity or scientific checkpoint compatibility.", "The receiving environment must be recreated/verified separately.", "Verification does not extract or overwrite files.", "SHA256 is an integrity checksum, not a digital signature."],
                "files":records,
            }
            archive.writestr(MANIFEST, _json_bytes(manifest), compress_type=zipfile.ZIP_DEFLATED)
        verified = verify_transfer(bundle)
        digest = verified["sha256"]
        with bundle.with_name(bundle.name + ".sha256").open("x", encoding="ascii") as handle:
            handle.write(digest + "  " + bundle.name + "\n")
        return {**verified, "status":"PACKED_AND_VERIFIED", "pack_and_verify_seconds":time.monotonic()-started,
                "destination":str(destination)}
    except BaseException:
        # Remove only the unique partial output created by this call, never a source.
        if created:
            try:
                bundle.unlink(missing_ok=True)
            except OSError:
                print(f"Unverified partial transfer retained: {bundle}", flush=True)
        raise


def verify_transfer(bundle, destination=None):
    """Stream-verify every payload; optionally check receiving files read-only.

    destination is a receiving workspace root, not an extraction request.
    A differing existing destination file is a conflict and raises TransferError.
    """
    started = time.monotonic()
    bundle = _absolute(bundle)
    if not bundle.is_file():
        raise TransferError("A transfer ZIP file is required.")
    destination = _absolute(destination) if destination is not None else None
    before = bundle.stat()
    matched, missing = 0, 0
    with zipfile.ZipFile(bundle, "r", allowZip64=True) as archive:
        infos = archive.infolist()
        if len(infos) > MAX_FILES + 1:
            raise TransferError("Too many ZIP members.")
        seen = set()
        names = set()
        for info in infos:
            _relative(info.filename)
            folded = info.filename.casefold()
            if folded in seen:
                raise TransferError("Duplicate or case-colliding ZIP member.")
            seen.add(folded)
            names.add(info.filename)
            mode = info.external_attr >> 16
            if info.is_dir() or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) and not stat.S_ISREG(mode)):
                raise TransferError("Only regular file members are accepted.")
            if info.flag_bits & 1 or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                raise TransferError("Encrypted or unsupported ZIP member.")
        _path_collisions(names)
        if MANIFEST not in names or archive.getinfo(MANIFEST).file_size > MAX_MANIFEST_BYTES:
            raise TransferError("Transfer manifest missing or too large.")
        manifest = _archive_json(archive, MANIFEST)
        if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
            raise TransferError("Unrecognized transfer manifest schema.")
        selection = manifest.get("selection")
        if not isinstance(selection, dict):
            raise TransferError("Transfer selection missing.")
        run = _relative(selection.get("run_relative_path"))
        prep = _relative(selection.get("preparation_relative_path"))
        if not run.startswith(RUN_PREFIX) or "/" in run[len(RUN_PREFIX):]:
            raise TransferError("Invalid selected run subtree.")
        if not prep.startswith(PREP_PREFIX) or not prep.endswith("/preparation"):
            raise TransferError("Invalid selected preparation subtree.")
        tech = selection.get("technical_evidence_relative_path")
        if tech:
            tech = _relative(tech)
            if not tech.startswith(TECH_PREFIX) or "/" in tech[len(TECH_PREFIX):]:
                raise TransferError("Invalid selected technical subtree.")
        revision = selection.get("revision")
        if not isinstance(revision, str) or not REVISION.fullmatch(revision):
            raise TransferError("Invalid selected frozen revision.")
        frozen_relative = _relative(selection.get("frozen_revision_pointer_relative_path"))
        if frozen_relative != AREA_PREFIX + "FROZEN_" + revision + ".json":
            raise TransferError("Selected FROZEN pointer path does not match its revision.")
        override_relative = selection.get("revision_settings_override_relative_path")
        if override_relative is not None and override_relative != SETTINGS_PREFIX + revision + ".json":
            raise TransferError("Selected settings override does not match its frozen revision.")
        records = manifest.get("files")
        if not isinstance(records, list) or not records or len(records) != manifest.get("file_count"):
            raise TransferError("Transfer manifest file count mismatch.")
        record_names, total = set(), 0
        for record in records:
            if not isinstance(record, dict):
                raise TransferError("Invalid transfer file record.")
            name = _relative(record.get("path"))
            size, expected = record.get("size_bytes"), record.get("sha256")
            if name in record_names or not name.startswith("repository/"):
                raise TransferError("Repeated or nonrepository payload record.")
            record_names.add(name)
            relative = name[len("repository/"):]
            if not _payload_allowed(relative, selection):
                raise TransferError(f"Payload outside selected EWELD source/data: {relative}")
            if any(_excluded_name(part) for part in relative.split("/")):
                raise TransferError(f"Excluded temporary/machine payload: {relative}")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0 or not isinstance(expected, str) or not SHA.fullmatch(expected):
                raise TransferError("Invalid file size or SHA256 in transfer manifest.")
            total += size
            if total > MAX_TOTAL_BYTES:
                raise TransferError("Transfer uncompressed size exceeds supported bound.")
            if name not in names or archive.getinfo(name).file_size != size:
                raise TransferError(f"ZIP/member length mismatch: {name}")
        if names != record_names | {MANIFEST} or total != manifest.get("total_uncompressed_bytes"):
            raise TransferError("Transfer ZIP has missing/extra files or total length mismatch.")
        required = {"repository/"+POINTER_PREP, "repository/"+run+"/EXECUTION_CONTRACT.json",
                    "repository/"+frozen_relative}
        if override_relative:
            required.add("repository/"+override_relative)
        if not required <= names:
            raise TransferError("Selected preparation/FROZEN/settings pointer or execution contract is missing.")
        saved_pointer = _archive_json(archive, "repository/"+POINTER_PREP)
        saved_contract = _archive_json(archive, "repository/"+run+"/EXECUTION_CONTRACT.json")
        if not isinstance(saved_pointer, dict) or saved_pointer.get("preparation_relative_path") != prep:
            raise TransferError("Selected preparation and saved pointer differ.")
        if not isinstance(saved_contract, dict) or saved_contract.get("technical_evidence_relative_path") != tech:
            raise TransferError("Selected technical evidence and execution contract differ.")
        if _frozen_pointer_name(saved_contract) != frozen_relative:
            raise TransferError("FROZEN pointer filename and saved contract revision differ.")
        saved_frozen = _archive_json(archive, "repository/"+frozen_relative)
        contract_sha = hashlib.sha256(archive.read("repository/"+run+"/EXECUTION_CONTRACT.json")).hexdigest()
        _check_frozen_pointer(saved_contract, saved_frozen, contract_sha, run, tech)
        if selection.get("frozen_contract_sha256") != contract_sha or selection.get("execution_fingerprint") != saved_contract.get("execution_fingerprint"):
            raise TransferError("Manifest frozen identity differs from its saved contract.")
        identities = {row["path"][len("repository/"):]:{"sha256":row["sha256"],"bytes":row["size_bytes"]} for row in records}
        _check_resume_sources_and_settings(saved_contract, saved_pointer,
            lambda relative:_archive_json(archive,"repository/"+relative), identities, override_relative)
        if "repository/"+POINTER_RUN in names:
            current = _archive_json(archive, "repository/"+POINTER_RUN)
            if not isinstance(current, dict) or current.get("run_relative_path") != run:
                raise TransferError("Saved current-run pointer selects a different run.")
        for index, record in enumerate(records, 1):
            digest, count = hashlib.sha256(), 0
            with archive.open(record["path"], "r") as handle:
                for chunk in iter(lambda: handle.read(CHUNK), b""):
                    digest.update(chunk)
                    count += len(chunk)
                    if count > record["size_bytes"]:
                        raise TransferError("ZIP entry exceeded its declared size.")
            if count != record["size_bytes"] or digest.hexdigest() != record["sha256"]:
                raise TransferError(f"Transfer payload hash mismatch: {record['path']}")
            if destination is not None:
                relative = record["path"][len("repository/"):]
                target = _absolute(destination.joinpath(*PurePosixPath(relative).parts))
                for parent in target.parents:
                    if parent == destination:
                        break
                    if parent.exists() and not parent.is_dir():
                        raise TransferError(f"Receiving parent is not a directory: {parent}")
                if target.exists():
                    if not target.is_file() or target.stat().st_size != count or _sha(target) != record["sha256"]:
                        raise TransferError(f"Receiving file conflict; no overwrite performed: {relative}")
                    matched += 1
                else:
                    missing += 1
            if index == 1 or index % 100 == 0 or index == len(records):
                print(f"TRANSFER verified {index}/{len(records)} files", flush=True)
    if _stat_key(before) != _stat_key(bundle.stat()):
        raise TransferError("Transfer ZIP changed during verification.")
    digest = _sha(bundle)
    sidecar = bundle.with_name(bundle.name + ".sha256")
    sidecar_verified = None
    if sidecar.exists():
        _absolute(sidecar)
        if not sidecar.is_file() or sidecar.stat().st_size > 8192:
            raise TransferError("Invalid transfer SHA256 sidecar.")
        parts = sidecar.read_text(encoding="utf-8-sig").strip().split(maxsplit=1)
        if not parts or parts[0].lower() != digest:
            raise TransferError("Transfer ZIP differs from its SHA256 sidecar.")
        sidecar_verified = True
    return {"status":"PASS", "schema":SCHEMA, "bundle_path":str(bundle), "sha256":digest,
            "file_count":len(records), "total_uncompressed_bytes":total,
            "archive_bytes":bundle.stat().st_size, **selection,
            "verification_seconds":time.monotonic()-started,
            "destination_checked":str(destination) if destination else None,
            "destination_existing_identical_files":matched,
            "destination_missing_files":missing,
            "sidecar_verified":sidecar_verified,
            "files_extracted_or_overwritten":0,
            "scope":"FILE_TRANSFER_INTEGRITY_ONLY_NOT_CHECKPOINT_SEMANTIC_ACCEPTANCE"}


def _retry_sharing(operation):
    """Bounded retries for sharing/access-denial races, never overwrite errors."""
    for attempt in range(8):
        try:
            return operation()
        except OSError as exc:
            transient = getattr(exc, "winerror", None) in {5, 32, 33} or exc.errno in {errno.EACCES, errno.EPERM, errno.EBUSY}
            if not transient or attempt == 7:
                raise
            time.sleep(min(.15 * (attempt + 1), 1.0))


def _publish_absent(source, target):
    """Same-volume atomic no-clobber publication; destination must not exist."""
    source, target = _absolute(source), _absolute(target)
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.MoveFileExW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
        kernel.MoveFileExW.restype = wintypes.BOOL

        def move():
            # WRITE_THROUGH only; deliberately no REPLACE_EXISTING flag.
            if not kernel.MoveFileExW(str(source), str(target), 8):
                raise ctypes.WinError(ctypes.get_last_error())
        _retry_sharing(move)
    else:
        # Hard link provides atomic O_EXCL semantics on the staging volume.
        _retry_sharing(lambda:os.link(source, target, follow_symlinks=False))
        # Publication already succeeded. A staging unlink failure must not hide
        # target ownership from the caller's rollback ledger.
        try:
            _retry_sharing(source.unlink)
        except OSError:
            pass


def _destination_rows(destination, records):
    existing, missing = [], []
    for row in records:
        relative = row["path"][len("repository/"):]
        target = _absolute(destination.joinpath(*PurePosixPath(relative).parts))
        for parent in target.parents:
            if parent == destination:
                break
            if parent.exists() and not parent.is_dir():
                raise TransferError("Receiving parent is not a directory: " + str(parent))
        if target.exists():
            if not target.is_file() or target.stat().st_size != row["size_bytes"] or _retry_sharing(lambda:_sha(target)) != row["sha256"]:
                raise TransferError("Receiving file conflict; no overwrite performed: " + relative)
            existing.append(row)
        else:
            missing.append(row)
    return existing, missing


def _restore_receipt(destination, token, report):
    folder = _absolute(destination / ".local/transfer_restore")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("RESTORE_" + token + ".json")
    with path.open("xb") as stream:
        stream.write(_json_bytes(report))
        stream.flush()
        os.fsync(stream.fileno())
    return str(path)


def restore_transfer(bundle, destination):
    """Verify, stage and add-only restore one frozen run; own destination lock.

    Existing byte-identical files are reused. Any known conflicting target is
    rejected before workspace mutation. A unique sibling staging directory keeps
    native atomic publication on the destination volume. No .git, environment or
    raw input files can be payloads. Caller must not nest workspace_lock.
    """
    from jeet_portable.common import workspace_lock
    started = time.monotonic()
    bundle, destination = _absolute(bundle), _absolute(destination)
    if destination.exists() and not destination.is_dir():
        raise TransferError("Restore destination must be a directory.")
    if not destination.parent.is_dir():
        raise TransferError("Create the destination parent directory before restoring.")
    verified = verify_transfer(bundle, destination=destination)
    bundle_before = _stat_key(bundle.stat())
    with zipfile.ZipFile(bundle) as archive:
        manifest = _archive_json(archive, MANIFEST)
    records = manifest["files"]
    original, missing = _destination_rows(destination, records)
    needed = sum(row["size_bytes"] for row in missing)
    if shutil.disk_usage(destination.parent).free < needed + 32 * 1024 * 1024:
        raise TransferError("Insufficient free space to stage missing transfer payloads.")
    token = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:10]
    staging = destination.parent / ("JEET_EWELD_RESTORE_STAGE_" + token)
    staging.mkdir(exist_ok=False)
    created, made_directories = [], []
    restore_report = {
        "schema":"JEET_EWELD8_ADD_ONLY_RESTORE_V1", "status":"STAGING",
        "bundle_path":str(bundle), "bundle_sha256":verified["sha256"],
        "destination":str(destination), "started_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_relative_path":verified["run_relative_path"],
        "frozen_revision_pointer_relative_path":verified["frozen_revision_pointer_relative_path"],
        "files_overwritten":0, "raw_or_venv_or_git_restored":False,
        "source_checksums_verified":True, "model_fit_or_prediction_performed":False,
    }
    try:
        with zipfile.ZipFile(bundle) as archive:
            for index, row in enumerate(missing, 1):
                relative = row["path"][len("repository/"):]
                staged = staging.joinpath(*PurePosixPath(relative).parts)
                staged.parent.mkdir(parents=True, exist_ok=True)
                digest, count = hashlib.sha256(), 0
                with archive.open(row["path"]) as source, staged.open("xb") as output:
                    for block in iter(lambda:source.read(CHUNK), b""):
                        output.write(block)
                        digest.update(block)
                        count += len(block)
                    output.flush()
                    os.fsync(output.fileno())
                if count != row["size_bytes"] or digest.hexdigest() != row["sha256"]:
                    raise TransferError("Staged transfer payload differs from its verified manifest: " + relative)
                if index == 1 or index % 50 == 0 or index == len(missing):
                    print(f"RESTORE staged {index}/{len(missing)} missing files",flush=True)
        if _stat_key(bundle.stat()) != bundle_before:
            raise TransferError("Transfer bundle changed while staging.")
        with workspace_lock(destination, "EWELD8_RESTORE_TRANSFER"):
            # No payload mutation until every target is rechecked under lock.
            current_existing, current_missing = _destination_rows(destination, records)
            staged_names = {row["path"] for row in missing}
            if any(row["path"] not in staged_names for row in current_missing):
                raise TransferError("A previously identical receiving file disappeared during staging; rerun restore.")
            restore_report["status"] = "RESTORING"
            try:
                for index, row in enumerate(current_missing, 1):
                    relative = row["path"][len("repository/"):]
                    target = _absolute(destination.joinpath(*PurePosixPath(relative).parts))
                    staged = staging.joinpath(*PurePosixPath(relative).parts)
                    parents = []
                    cursor = target.parent
                    while cursor != destination and not cursor.exists():
                        parents.append(cursor)
                        cursor = cursor.parent
                    for directory in reversed(parents):
                        directory.mkdir(exist_ok=False)
                        made_directories.append(directory)
                    _publish_absent(staged, target)
                    # Record ownership before readback so a transient read failure
                    # can still roll back only this invocation's newly added file.
                    created.append((target, row))
                    if target.stat().st_size != row["size_bytes"] or _retry_sharing(lambda:_sha(target)) != row["sha256"]:
                        raise TransferError("Restored file readback differs: " + relative)
                    if index == 1 or index % 50 == 0 or index == len(current_missing):
                        print(f"RESTORE committed {index}/{len(current_missing)} new files",flush=True)
                complete, absent = _destination_rows(destination, records)
                if absent or len(complete) != len(records):
                    raise TransferError("Receiving file set is incomplete after restore.")
                restore_report.update(status="RESTORED_AND_VERIFIED",files_created=len(created),
                    files_reused=len(current_existing),file_count=len(records),
                    restore_wall_seconds=time.monotonic()-started,
                    completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    full_frozen_run_file_set_verified=True, scientific_checkpoint_compatibility="RECHECK_BY_RESUME")
                receipt = _restore_receipt(destination,token,restore_report)
                return {**restore_report,"receipt_path":receipt}
            except BaseException as exc:
                rolled_back, retained = [], []
                for path,row in reversed(created):
                    try:
                        if path.is_file() and path.stat().st_size == row["size_bytes"] and _sha(path) == row["sha256"]:
                            _retry_sharing(path.unlink)
                            rolled_back.append(path.relative_to(destination).as_posix())
                        elif path.exists():
                            retained.append({"path":path.relative_to(destination).as_posix(),"reason":"changed after creation; preserved"})
                    except OSError as rollback_error:
                        retained.append({"path":path.relative_to(destination).as_posix(),"reason":str(rollback_error)})
                for directory in reversed(made_directories):
                    try:
                        directory.rmdir()
                    except OSError:
                        pass
                restore_report.update(status="FAILED",error=str(exc),rolled_back_files=rolled_back,
                                      retained_new_files=retained,existing_files_overwritten=0,
                                      restore_wall_seconds=time.monotonic()-started)
                try:
                    receipt = _restore_receipt(destination,token,restore_report)
                    print("RESTORE failure receipt: " + receipt,flush=True)
                except Exception:
                    pass
                raise
    finally:
        # This unique directory was created by this call; no source or receiving
        # input/checkpoint subtree is recursively removed.
        try:
            shutil.rmtree(staging)
        except OSError:
            print("RESTORE staging evidence retained: " + str(staging),flush=True)
