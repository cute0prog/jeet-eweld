"""Small local I/O primitives. Only the new analysis namespace is writable."""
from __future__ import annotations

import contextlib
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath
import time
import uuid
from datetime import datetime, timezone


class NofitError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise NofitError(str(message))


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def log(message):
    print('[' + utc_now() + '] ' + str(message), flush=True)


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'item'):
        return json_ready(value.item())
    if isinstance(value, float):
        require(math.isfinite(value), 'Non-finite scalar cannot enter an evidence JSON.')
    return value


def fingerprint(value):
    data = json.dumps(json_ready(value), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    path = Path(path)
    last = None
    for delay in [0, .1, .25, .5, 1.0]:
        if delay:
            time.sleep(delay)
        try:
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(block)
            return h.hexdigest()
        except PermissionError as exc:
            last = exc
    raise NofitError('File remained inaccessible after bounded read retries: ' + str(path)) from last


def load_json(path):
    path = Path(path)
    last = None
    for delay in [0, .1, .25, .5, 1.0]:
        if delay:
            time.sleep(delay)
        try:
            with path.open('r', encoding='utf-8-sig') as stream:
                return json.load(stream)
        except PermissionError as exc:
            last = exc
    raise NofitError('JSON remained inaccessible after bounded read retries: ' + str(path)) from last


def assert_no_reparse(path):
    path = Path(path).absolute()
    for current in [path, *path.parents]:
        if current.exists() or current.is_symlink():
            require(not current.is_symlink(), 'Symbolic link is not permitted in analysis/input paths: ' + str(current))
            attrs = getattr(current.stat(follow_symlinks=False), 'st_file_attributes', 0)
            require(not (attrs & 0x400), 'Windows reparse point requires an ordinary directory copy: ' + str(current))


def safe_under(root, relative):
    root = Path(root).absolute()
    text = str(relative).replace('\\', '/')
    rel = Path(text)
    require(not rel.is_absolute() and not PureWindowsPath(str(relative)).is_absolute(), 'Expected a relative path: ' + str(relative))
    require('..' not in rel.parts and not PureWindowsPath(str(relative)).drive, 'Path escape rejected: ' + str(relative))
    candidate = root / rel
    assert_no_reparse(candidate)
    try:
        candidate.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise NofitError('Path escaped its owner root: ' + str(relative)) from exc
    return candidate


def atomic_bytes(path, payload):
    path = Path(path)
    assert_no_reparse(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with tmp.open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        last = None
        for delay in [0, .1, .25, .5, 1., 2.]:
            if delay:
                time.sleep(delay)
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                last = exc
        raise NofitError('Atomic result replacement remained blocked: ' + str(path)) from last
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def atomic_json(path, value):
    payload = json.dumps(json_ready(value), ensure_ascii=False, sort_keys=True,
                         indent=2, allow_nan=False).encode('utf-8') + b'\n'
    atomic_bytes(path, payload)


def csv_payload(records, fields=None):
    records = list(records)
    if fields is None:
        fields = list(dict.fromkeys(k for r in records for k in r))
    fields = fields or ['status']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n', extrasaction='raise')
    writer.writeheader()
    for record in records:
        row = {}
        for k, v in record.items():
            if isinstance(v, (dict, list, tuple)):
                row[k] = json.dumps(json_ready(v), sort_keys=True, separators=(',', ':'), ensure_ascii=False)
            else:
                row[k] = v
        writer.writerow(row)
    return stream.getvalue().encode('utf-8-sig')


def write_csv(path, records, fields=None):
    path = Path(path)
    payload = csv_payload(records, fields)
    if path.name.endswith('.gz'):
        payload = gzip.compress(payload, compresslevel=6, mtime=0)
    atomic_bytes(path, payload)


def read_csv(path):
    path = Path(path)
    opener = gzip.open if path.name.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def file_identity(path, root=None):
    path = Path(path)
    assert_no_reparse(path)
    return {'path': path.relative_to(Path(root)).as_posix() if root is not None else str(path),
            'bytes': path.stat().st_size, 'sha256': sha256_file(path)}


@contextlib.contextmanager
def writer_lock(path):
    """OS-released local lock; never looks at GPU/process ownership elsewhere."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_no_reparse(path)
    stream = path.open('a+b')
    locked = False
    try:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except (OSError, BlockingIOError) as exc:
            raise NofitError('Another writer owns this no-fit analysis namespace. Existing work was preserved: ' + str(path)) from exc
        yield
    finally:
        if locked:
            with contextlib.suppress(OSError):
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()
