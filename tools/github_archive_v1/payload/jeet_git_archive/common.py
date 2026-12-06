"""Local evidence I/O. No model, GPU, credential or global Git operations."""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import time
import uuid


class ArchiveError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ArchiveError(str(message))


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]


def log(message):
    print('[' + now() + '] ' + str(message), flush=True)


def assert_plain(path):
    path = Path(path).absolute()
    for p in [path, *path.parents]:
        if p.exists() or p.is_symlink():
            require(not p.is_symlink() and not (getattr(p.stat(follow_symlinks=False), 'st_file_attributes', 0) & 0x400),
                    'Reparse/symlink path is not accepted: ' + str(p))


def safe_path(root, relative):
    root = Path(root).absolute()
    value = str(relative).replace('\\', '/')
    require(value and not value.startswith('/') and not PureWindowsPath(value).drive and ':' not in value
            and all(p not in ('', '.', '..') for p in value.split('/')), 'Unsafe relative path: ' + value)
    path = root / value
    assert_plain(path)
    require(path.resolve().is_relative_to(root.resolve()), 'Path escaped its root: ' + value)
    return path


def sha256(path):
    last = None
    for pause in (0, .1, .3, .6, 1.0):
        if pause:
            time.sleep(pause)
        try:
            h = hashlib.sha256()
            with Path(path).open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(block)
            return h.hexdigest()
        except PermissionError as exc:
            last = exc
    raise ArchiveError('File remained inaccessible after bounded retries: ' + str(path)) from last


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def atomic_bytes(path, content):
    path = Path(path)
    assert_plain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with tmp.open('xb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        last = None
        for pause in (0, .1, .3, .6, 1.0):
            if pause:
                time.sleep(pause)
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                last = exc
        raise ArchiveError('Evidence file replacement remained blocked: ' + str(path)) from last
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))


@contextlib.contextmanager
def writer_lock(path):
    path = Path(path)
    assert_plain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+b')
    held = False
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
            held = True
        except OSError as exc:
            raise ArchiveError('Another Git archive operation is using this workspace. Completed data and Git state were preserved.') from exc
        yield
    finally:
        if held:
            with contextlib.suppress(OSError):
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def install_helper(root, package):
    """Add the exact helper package to its own Git-visible directory once."""
    root, package = Path(root).resolve(), Path(package).resolve()
    destination = safe_path(root, 'tools/github_archive_v1')
    manifest = read_json(package / 'PACKAGE_MANIFEST.json')
    records = list(manifest['files'])
    records.append({'path': 'PACKAGE_MANIFEST.json', 'bytes': (package / 'PACKAGE_MANIFEST.json').stat().st_size,
                    'sha256': sha256(package / 'PACKAGE_MANIFEST.json')})
    planned, seen = [], set()
    for row in records:
        rel = row['path']
        require(rel.casefold() not in seen, 'Duplicate helper manifest path: ' + rel)
        seen.add(rel.casefold())
        source = safe_path(package, rel)
        target = safe_path(destination, rel)
        require(source.is_file() and source.stat().st_size == row['bytes'] and sha256(source) == row['sha256'],
                'Helper package identity mismatch: ' + rel)
        if target.exists():
            require(target.is_file() and target.stat().st_size == row['bytes'] and sha256(target) == row['sha256'],
                    'Existing helper file differs; no helper replacement was started: ' + str(target))
        planned.append((source, target, row))
    added, reused = [], []
    for source, target, row in planned:
        if target.exists():
            require(sha256(target) == row['sha256'], 'Helper destination changed after preflight: ' + str(target))
            reused.append(target.relative_to(root).as_posix())
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive create is add-only; if interrupted, the exact conflicting
        # file is reported on the next invocation instead of being overwritten.
        temporary = target.with_name('.new-' + uuid.uuid4().hex)
        try:
            with source.open('rb') as incoming, temporary.open('xb') as outgoing:
                for block in iter(lambda: incoming.read(1024 * 1024), b''):
                    outgoing.write(block)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            require(sha256(temporary) == row['sha256'], 'Copied helper bytes differ: ' + row['path'])
            # os.rename refuses an existing destination on Windows. Hardlink
            # gives equivalent add-only behavior on the Linux build fixtures.
            if os.name == 'nt':
                os.rename(temporary, target)
            else:
                os.link(temporary, target)
                temporary.unlink()
            added.append(target.relative_to(root).as_posix())
        finally:
            if temporary.exists():
                with contextlib.suppress(OSError):
                    temporary.unlink()
    return {'status': 'HELPER_INSTALLED_VERIFIED', 'relative_path': 'tools/github_archive_v1',
            'added_files': added, 'identical_reused_files': reused,
            'existing_files_replaced': 0}
