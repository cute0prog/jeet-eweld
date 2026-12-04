"""Optional, non-destructive raw EWELD input copy into the separate repository.

The CLI holds ROOT/.local/WORK.lock. This helper does not acquire a second
workspace lock and never extracts archives, installs packages or writes source.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from . import transfer as t

SCHEMA = "JEET_EWELD_INPUT_COPY_V2"
FORBIDDEN_DIRECTORIES = t.EXCLUDED_NAMES | {
    "code", "results", "cache", "scripts", "tools", "environment", "configs", "docs",
}
RAW_SUFFIXES = {".csv", ".zip", ".xlsx", ".xls", ".txt", ".md", ".json",
                ".parquet", ".feather", ".npz", ".npy", ".gz", ".xml"}


def _recognized_inputs(source: Path) -> bool:
    names = {item.name.casefold(): item for item in source.iterdir()}
    archive = names.get("eweld.zip")
    if archive is not None and archive.is_file():
        return True
    for relative in ("EWELD/Electricity Consumption", "Electricity Consumption", "EWELD/C", "C"):
        path = source / relative
        if path.is_dir():
            return True
    return False


def _inventory(source: Path, *, allow_empty=False, allow_temps=False) -> list[dict]:
    records, spellings = [], {}
    for current, directories, filenames in os.walk(source, followlinks=False):
        current = Path(current)
        for name in sorted(directories):
            child = current / name
            if name.casefold() in FORBIDDEN_DIRECTORIES:
                raise t.TransferError(f"Unexpected code/environment/project subtree inside inputs: {child}")
            t._safe_absolute(child)
        for name in sorted(filenames):
            child = current / name
            t._safe_absolute(child)
            if allow_temps and t.TEMP_RE.match(name):
                if not child.is_file():
                    raise t.TransferError(f"Unsafe temporary raw-input file: {child}")
                continue
            if name.casefold() in t.EXCLUDED_NAMES or child.suffix.lower() not in RAW_SUFFIXES:
                raise t.TransferError(f"Unreviewed raw-input file type or excluded file: {child}")
            relative = "eweld/inputs/" + child.relative_to(source).as_posix()
            parts = t._allowed_path(relative).parts
            for i in range(1, len(parts) + 1):
                prefix = "/".join(parts[:i])
                prior = spellings.setdefault(prefix.casefold(), prefix)
                if prior != prefix:
                    raise t.TransferError(f"Windows file/directory spelling collision: {relative}")
            records.append(t._file_record(child, relative))
            if len(records) > t.MAX_FILES:
                raise t.TransferError("Raw-input file count limit exceeded.")
    if not records and not allow_empty:
        raise t.TransferError("The selected raw-input directory is empty.")
    if sum(row["bytes"] for row in records) > t.MAX_TOTAL_BYTES:
        raise t.TransferError("Raw-input total byte-count limit exceeded.")
    return sorted(records, key=lambda row: row["path"])


def copy_inputs(source_inputs: Path, root: Path) -> dict:
    """Copy only the explicitly chosen input directory contents, preserving source.

    A target with identical files is resumed; different or extra files fail
    before any copy. ROOT must already be the dedicated EWELD Git repository.
    Initial uncommitted scaffold files are allowed because import precedes Save.
    The caller must hold the standard workspace lock throughout this operation.
    """
    source, root = t._safe_absolute(source_inputs), t._safe_absolute(root)
    t._disjoint(source, root)
    if not source.is_dir():
        raise t.TransferError("SourceInputs must be an existing explicit input directory.")
    t._workspace_layout(root)
    repository = t._git_metadata(root, require_clean=False, require_commit=False)
    if not _recognized_inputs(source):
        raise t.TransferError("Selected SourceInputs lacks EWELD.zip or an EWELD electricity tree; select only the input directory.")
    records = _inventory(source)
    target_inputs = t._safe_absolute(root / "eweld" / "inputs")
    existing = [] if not target_inputs.exists() else _inventory(target_inputs, allow_empty=True, allow_temps=True)
    expected = {row["path"]: row for row in records}
    if any(expected.get(row["path"]) != row for row in existing):
        raise t.TransferError("Existing raw input has different or unplanned files; no files were replaced.")
    missing, same = t._preflight_destination(root, records)
    largest = max((row["bytes"] for row in missing), default=0)
    t._space_check(root, sum(row["bytes"] for row in missing) + largest)
    # No copy or directory creation occurs until every collision and budget is checked.
    t._clean_temps(t._safe_child(root, row["path"]).parent for row in records)
    copied = reused = 0
    for row in missing:
        relative = Path(*row["path"].split("/")[2:])
        state = t._copy_new(source / relative, root, row)
        copied += int(state == "COPIED")
        reused += int(state != "COPIED")
    if _inventory(source) != records:
        raise t.TransferError("Source input changed during copying; this import is not accepted as complete.")
    if _inventory(target_inputs) != records:
        raise t.TransferError("Copied input file list or hashes differ from the source snapshot.")
    if t._git_metadata(root, require_clean=False, require_commit=False) != repository:
        raise t.TransferError("Repository identity/source state changed while raw inputs were copied.")
    return {
        "schema": SCHEMA, "dataset": t.DATASET, "project": t.PROJECT,
        "status": "INPUTS_COPIED_VERIFIED", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_inputs": str(source), "target_inputs": str(target_inputs),
        "source_preserved": True, "file_count": len(records),
        "total_bytes": sum(row["bytes"] for row in records),
        "copied_files": copied, "reused_files": len(same) + reused,
        "repository": repository, "files": records,
        "limitations": ["File hashes verify raw bytes only; CSV suitability is checked by preparation.",
                         "This report does not claim model training or checkpoint recovery."],
    }
