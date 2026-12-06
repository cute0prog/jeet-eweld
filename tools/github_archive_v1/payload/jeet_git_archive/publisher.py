"""Explicit-file Git backup to the already configured EWELD repository.

This module never rewrites Git history, changes a remote, pulls/rebases, or
removes working files. The user's request authorizes the ordinary commit and
push; every uploaded file remains named in a concrete plan before those steps.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone


EXPECTED_REMOTE = 'https://github.com/cute0prog/jeet-eweld.git'
ARCHIVE_PREFIX = 'eweld/docs/experiment_records/'
MAX_NEW_FILE_BYTES = 45 * 1024 * 1024
MAX_GITHUB_BLOB_BYTES = 100 * 1024 * 1024
SOURCE_PREFIXES = ('tools/', 'eweld/code/', 'eweld/configs/', 'eweld/scripts/',
                   'eweld/tests/', 'eweld/environment/', 'eweld/docs/')
ROOT_FILES = {'.gitignore', '.gitattributes', '.editorconfig', 'README.md', 'README_KO.md',
              'LICENSE', 'LICENSE.txt', 'LICENSE.md', 'NOTICE', 'NOTICE.txt', 'pyproject.toml',
              'requirements.txt', 'SOURCE_PROVENANCE.json'}
EWELD_ROOT_FILES = {'eweld/' + name for name in ROOT_FILES}
TEXT_SUFFIXES = {'.py', '.ps1', '.psm1', '.psd1', '.json', '.toml', '.yaml', '.yml', '.ini',
                '.cfg', '.txt', '.md', '.rst', '.sh', '.bat', '.cmd', '.csv', '.svg', '.ipynb', '.lock', '.sha256', '.sha256sum'}
OTHER_SUFFIXES = {'.png', '.jpg', '.jpeg', '.pdf'}
SPECIAL_FILES = {'.gitattributes', '.gitignore', '.gitkeep', '.editorconfig', 'LICENSE', 'NOTICE'}
EXCLUDED_SEGMENTS = {'inputs', 'results', 'cache', 'caches', 'checkpoints', 'predictions', 'preparation',
                     'node_modules', 'site-packages', '__pycache__', 'venv', 'envs', '.git', '.local',
                     'local_config', 'transfers', 'returns'}
EXCLUDED_SUFFIXES = {'.pt', '.pth', '.ckpt', '.npz', '.npy', '.parquet', '.feather', '.pkl', '.pickle',
                     '.zip', '.7z', '.tar', '.sqlite', '.sqlite3', '.db', '.exe', '.dll', '.so', '.pyc'}
SECRET_PATTERNS = (
    ('private_key', re.compile(br'-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----')),
    ('github_token', re.compile(br'(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}(?![A-Za-z0-9])')),
    ('github_fine_grained_token', re.compile(br'github_pat_[A-Za-z0-9_]{20,}')),
    ('credential_url', re.compile(br'https?://[^\s/:@]{1,100}:[^\s/@]{3,300}@(?:github\.com|api\.github\.com)')),
)


class PublisherError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise PublisherError(message)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    temp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    temp.write_bytes(content)
    for attempt in range(5):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.2 * (attempt + 1))


def _safe_message(text):
    text = re.sub(r'https?://[^\s/@]+@', 'https://[credential-redacted]@', text)
    for name, pattern in SECRET_PATTERNS:
        text = pattern.sub(('[' + name + '-redacted]').encode(), text.encode('utf-8', 'replace')).decode('utf-8', 'replace')
    return text.strip()


def _git(root, arguments, *, input_bytes=None, check=True, live=False):
    command = ['git', '-c', 'core.quotepath=false', '-C', str(root), *arguments]
    try:
        if live:
            result = subprocess.run(command, input=input_bytes, check=False)
            output = b''
        else:
            result = subprocess.run(command, input=input_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            output = result.stdout
    except OSError as exc:
        raise PublisherError('Git could not be started: ' + str(exc)) from exc
    if check and result.returncode != 0:
        details = _safe_message(result.stderr.decode('utf-8', 'replace')) if not live else 'See the preceding Git output.'
        raise PublisherError('Git ' + arguments[0] + ' failed (exit ' + str(result.returncode) + '): ' + details)
    return result.returncode, output


def _text(root, *arguments, check=True):
    code, data = _git(root, list(arguments), check=check)
    return code, data.decode('utf-8', 'strict').strip()


def _paths(data):
    return [v.decode('utf-8', 'strict') for v in data.split(b'\0') if v]


def _validate_remote_url(value):
    value = value.strip()
    accepted = {
        'https://github.com/cute0prog/jeet-eweld', 'https://github.com/cute0prog/jeet-eweld.git',
        'git@github.com:cute0prog/jeet-eweld', 'git@github.com:cute0prog/jeet-eweld.git',
        'ssh://git@github.com/cute0prog/jeet-eweld', 'ssh://git@github.com/cute0prog/jeet-eweld.git',
    }
    _require(value in accepted,
             'The configured remote is not the exact requested cute0prog/jeet-eweld destination, or its URL contains credentials. '
             'No remote was changed; inspect it locally without sharing tokens.')
    return EXPECTED_REMOTE


def _no_reparse(path):
    path = Path(path).absolute()
    for candidate in (path, *path.parents):
        if candidate.exists() or candidate.is_symlink():
            _require(not candidate.is_symlink() and not (getattr(candidate.stat(follow_symlinks=False), 'st_file_attributes', 0) & 0x400),
                     'A symbolic link/reparse point cannot be uploaded automatically: ' + str(candidate))


def _safe_path(relative):
    _require(isinstance(relative, str) and relative and '\\' not in relative and not relative.startswith('/'), 'Invalid Git relative path.')
    parts = relative.split('/')
    _require(all(part not in ('', '.', '..') and not re.search(r'[<>:"|?*\x00-\x1f]', part) for part in parts),
             'A Git path requires manual review before upload: ' + relative)
    return parts


def path_policy(relative):
    """Return (allowed, kind, reason); archive is a narrow result exception."""
    parts = _safe_path(relative)
    lower_parts = [part.lower() for part in parts]
    basename = parts[-1]
    lower = basename.lower()
    kind = 'archive' if relative.startswith(ARCHIVE_PREFIX) else 'source'
    if any(p in EXCLUDED_SEGMENTS or p.startswith('.venv') for p in lower_parts):
        return False, kind, 'data_cache_environment_or_generated_result_path'
    if lower == '.env' or lower.startswith('.env.') or re.match(r'^(?:id_rsa|id_ed25519|id_ecdsa)(?:\.|$)', lower):
        return False, kind, 'credential_filename'
    if lower in {'credentials.json', 'secrets.json', 'secrets.yaml', 'secrets.yml', 'token.json'} or Path(lower).suffix in {'.pem', '.key', '.pfx', '.p12'}:
        return False, kind, 'credential_filename'
    if re.fullmatch(r'u\d+\.csv', lower):
        return False, kind, 'raw_customer_input'
    suffix = Path(lower).suffix
    if suffix in EXCLUDED_SUFFIXES:
        return False, kind, 'binary_dataset_checkpoint_or_archive'
    if kind == 'archive':
        compressed_text = re.search(r'\.(?:csv|json|txt|md|svg|sha256|sha256sum)\.gz$|\.part[0-9]+\.gz$', lower) is not None
        permitted = suffix in TEXT_SUFFIXES | OTHER_SUFFIXES or compressed_text or basename in SPECIAL_FILES
        return permitted, kind, '' if permitted else 'unrecognized_curated_result_type'
    if not (relative in ROOT_FILES or relative in EWELD_ROOT_FILES or relative.startswith(SOURCE_PREFIXES)):
        return False, kind, 'outside_EWELD_source_scope'
    permitted = suffix in TEXT_SUFFIXES | OTHER_SUFFIXES or basename in SPECIAL_FILES or relative in ROOT_FILES
    return permitted, kind, '' if permitted else 'unrecognized_source_type'


def _scan_secrets(stream, relative):
    previous = b''
    while True:
        block = stream.read(1024 * 1024)
        if not block:
            return
        probe = previous + block
        for name, pattern in SECRET_PATTERNS:
            _require(pattern.search(probe) is None,
                     'Possible ' + name + ' in ' + relative + '; content was not printed or uploaded.')
        previous = probe[-1024:]


def _file_identity(root, relative):
    path = Path(root) / relative
    _no_reparse(path)
    stat = path.stat()
    _require(path.is_file(), 'Planned source is not an ordinary file: ' + relative)
    _require(stat.st_size <= MAX_NEW_FILE_BYTES, 'File exceeds the 45 MiB upload policy: ' + relative + '. Keep the original local; use the curated compressed/chunked result archive.')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    with (gzip.open(path, 'rb') if relative.lower().endswith('.gz') else path.open('rb')) as stream:
        _scan_secrets(stream, relative)
    after = path.stat()
    _require((stat.st_size, stat.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Source changed while planning upload: ' + relative)
    return {'path': relative, 'bytes': stat.st_size, 'sha256': h.hexdigest(), 'kind': path_policy(relative)[1]}


def _logical_index(root):
    _, entries = _git(root, ['ls-files', '--stage', '-z'])
    return hashlib.sha256(entries).hexdigest()


def inspect_repository(root, remote='origin'):
    root = Path(root).absolute()
    _no_reparse(root)
    _require(root.is_dir(), 'Existing EWELD root is absent: ' + str(root))
    _, top = _text(root, 'rev-parse', '--show-toplevel')
    _require(Path(top).resolve() == root.resolve(), 'Root must be the existing EWELD Git repository top directory.')
    _, branch = _text(root, 'symbolic-ref', '--quiet', '--short', 'HEAD')
    _git(root, ['check-ref-format', '--branch', branch])
    _require(remote == 'origin', 'Only the existing origin remote is supported.')
    for arguments in (['remote', 'get-url', '--all', remote], ['remote', 'get-url', '--push', '--all', remote]):
        _, result = _git(root, arguments)
        values = result.decode('utf-8').strip().splitlines()
        _require(len(values) == 1, 'Expected exactly one fetch and one push URL for origin; no remote was changed.')
        _validate_remote_url(values[0])
    _, mirror = _text(root, 'config', '--bool', '--get', 'remote.' + remote + '.mirror', check=False)
    _require(mirror != 'true', 'A mirror remote is not accepted for this ordinary branch upload.')
    _, unmerged = _git(root, ['ls-files', '--unmerged', '-z'])
    _require(not unmerged, 'The index has unresolved merge entries; no staging or commit was performed.')
    for marker in ('MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'rebase-merge', 'rebase-apply'):
        _, name = _text(root, 'rev-parse', '--git-path', marker)
        path = Path(name) if Path(name).is_absolute() else root / name
        _require(not path.exists(), 'An unfinished Git merge/rebase/cherry-pick must be resolved before archive upload.')
    rc, head = _text(root, 'rev-parse', '--verify', 'HEAD', check=False)
    head = head if rc == 0 else None
    _, staged = _git(root, ['diff', '--cached', '--name-only', '-z'])
    name_rc, name = _text(root, 'config', '--get', 'user.name', check=False)
    email_rc, email = _text(root, 'config', '--get', 'user.email', check=False)
    _, version = _text(root, '--version')
    return {'root': str(root.resolve()), 'branch': branch, 'head': head,
            'remote': remote, 'remote_url': EXPECTED_REMOTE, 'index_signature': _logical_index(root),
            'staged_paths': _paths(staged), 'git_version': version,
            'user_name_configured': name_rc == 0 and bool(name),
            'user_email_configured': email_rc == 0 and bool(email)}


def plan_sources(root):
    root = Path(root).resolve()
    repo = inspect_repository(root)
    _, tracked_raw = _git(root, ['ls-files', '-z'])
    tracked = set(_paths(tracked_raw))
    _, untracked_raw = _git(root, ['ls-files', '--others', '--exclude-standard', '-z'])
    untracked = set(_paths(untracked_raw))
    candidates = tracked | untracked
    files, deletions, excluded = [], [], []
    for relative in sorted(candidates):
        allowed, kind, reason = path_policy(relative)
        if not allowed:
            _require(relative not in tracked, 'A tracked file is outside the source/curated-result upload scope: ' + relative + ' (' + reason + '). It was not removed or unstaged.')
            excluded.append({'path': relative, 'reason': reason})
            continue
        path = root / relative
        if path.is_file() or path.is_symlink():
            files.append(_file_identity(root, relative))
        elif relative in tracked:
            _require(not path.exists(), 'Tracked file path became a directory: ' + relative)
            deletions.append(relative)
    allowed_candidates = {row['path'] for row in files} | set(deletions)
    for relative in repo['staged_paths']:
        _require(relative in allowed_candidates, 'Unrelated pre-staged changes exist: ' + relative + '. The index was preserved; no staging or commit was performed.')
    # Ignored archive files are still part of the explicitly authorized archive.
    # Source files intentionally ignored by Git are reported, never force-added.
    _, ignored_raw = _git(root, ['ls-files', '--others', '--ignored', '--exclude-standard', '-z'])
    ignored_source = []
    for relative in _paths(ignored_raw):
        allowed, kind, _ = path_policy(relative)
        if allowed and kind == 'archive':
            files.append(_file_identity(root, relative))
        elif allowed:
            ignored_source.append(relative)
    _require(not ignored_source, 'Source-looking files are excluded by current Git ignore rules; no rules were changed. Review: ' + ', '.join(ignored_source[:10]))
    files.sort(key=lambda r: r['path'])
    stable = {'schema': 'JEET_EWELD_GIT_UPLOAD_PLAN_V1', 'root': str(root), 'repository': repo,
              'files': files, 'deletions': deletions, 'ignored_source_paths': ignored_source,
              'excluded_untracked': excluded}
    return {**stable, 'plan_fingerprint': _fingerprint(stable)}


def _verify_worktree(root, plan):
    for row in plan['files']:
        identity = _file_identity(root, row['path'])
        _require(identity == row, 'A planned source/result changed; prepare a fresh upload plan: ' + row['path'])
    for relative in plan['deletions']:
        _require(not (Path(root) / relative).exists(), 'A planned deletion was recreated; prepare a fresh upload plan: ' + relative)


def _remote_head(root, branch):
    _, data = _git(root, ['ls-remote', '--heads', 'origin', 'refs/heads/' + branch])
    rows = data.decode('utf-8').strip().splitlines()
    if not rows:
        return None
    _require(len(rows) == 1 and rows[0].split()[1] == 'refs/heads/' + branch, 'Remote branch lookup was ambiguous.')
    oid = rows[0].split()[0]
    _require(re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', oid) is not None, 'Remote returned an invalid commit identity.')
    return oid


def _preflight_remote(root, repo):
    remote = _remote_head(root, repo['branch'])
    if remote is None:
        return {'remote_commit': None, 'relation': 'NEW_REMOTE_BRANCH'}
    _git(root, ['fetch', '--no-tags', 'origin', 'refs/heads/' + repo['branch']])
    _, fetched = _text(root, 'rev-parse', '--verify', 'FETCH_HEAD')
    _require(repo['head'] is not None, 'Remote branch has commits but the local branch is unborn; select its checkout before uploading.')
    code, _ = _git(root, ['merge-base', '--is-ancestor', fetched, repo['head']], check=False)
    _require(code == 0, 'REMOTE_RECONCILIATION_REQUIRED: origin/' + repo['branch'] + ' has commits not included locally. '
             'No pull, rebase, reset, force push, staging or commit was performed. Preserve the prepared archive and reconcile the branches first.')
    return {'remote_commit': fetched, 'relation': 'SAME' if fetched == repo['head'] else 'LOCAL_AHEAD'}


def _stage(root, files, deletions):
    normal = [row['path'] for row in files if row['kind'] == 'source'] + [p for p in deletions if not p.startswith(ARCHIVE_PREFIX)]
    archive = [row['path'] for row in files if row['kind'] == 'archive'] + [p for p in deletions if p.startswith(ARCHIVE_PREFIX)]
    for paths, force in ((normal, False), (archive, True)):
        if paths:
            arguments = ['add', '--all'] + (['--force'] if force else []) + ['--pathspec-from-file=-', '--pathspec-file-nul']
            _git(root, arguments, input_bytes=b''.join(p.encode('utf-8') + b'\0' for p in paths))


def _verify_staged_tree(root, plan):
    expected = {row['path']: row for row in plan['files']}
    _, data = _git(root, ['ls-files', '--stage', '-z'])
    actual = {}
    for entry in data.split(b'\0'):
        if not entry:
            continue
        meta, path_bytes = entry.split(b'\t', 1)
        mode, oid, stage = meta.decode('ascii').split()
        relative = path_bytes.decode('utf-8')
        _require(mode in ('100644', '100755') and stage == '0', 'A non-ordinary or unresolved Git entry needs review: ' + relative)
        _require(relative in expected, 'The index contains an unplanned path: ' + relative + '. It was not committed.')
        _, content = _git(root, ['cat-file', 'blob', oid])
        row = expected[relative]
        _require(len(content) == row['bytes'] and hashlib.sha256(content).hexdigest() == row['sha256'],
                 'Git clean filters or line-ending conversion changed the planned bytes: ' + relative +
                 '. No commit or push was performed; audited source/result bytes must be preserved by .gitattributes.')
        _scan_secrets(gzip.GzipFile(fileobj=io.BytesIO(content)) if relative.endswith('.gz') else io.BytesIO(content), relative)
        actual[relative] = oid
    _require(set(actual) == set(expected), 'The staged tree is missing planned source/result files.')
    return actual


def _outgoing_audit(root, head, remote_commit):
    arguments = ['rev-list', head] + (['^' + remote_commit] if remote_commit else [])
    _, commits_raw = _git(root, arguments)
    commits = commits_raw.decode('ascii').split()
    for commit in commits:
        _, changed = _git(root, ['diff-tree', '--root', '--no-commit-id', '--name-only', '-r', '-z', commit])
        for relative in _paths(changed):
            allowed, _, reason = path_policy(relative)
            _require(allowed, 'An outgoing historical commit contains an excluded path: ' + relative + ' (' + reason + '). '
                     'Deleting it from HEAD alone does not remove historical bytes; no history was rewritten or pushed.')
    _, objects_raw = _git(root, ['rev-list', '--objects', head] + (['^' + remote_commit] if remote_commit else []))
    objects = {}
    for line in objects_raw.decode('utf-8').splitlines():
        parts = line.split(' ', 1)
        objects[parts[0]] = parts[1] if len(parts) == 2 else None
    if not objects:
        return {'status': 'PASS', 'outgoing_commits': 0, 'outgoing_blobs': 0, 'largest_blob_bytes': 0, 'large_existing_blobs': []}
    _, metadata = _git(root, ['cat-file', '--batch-check=%(objectname) %(objecttype) %(objectsize)'],
                       input_bytes=('\n'.join(objects) + '\n').encode('ascii'))
    count, largest, warnings = 0, 0, []
    for line in metadata.decode('ascii').splitlines():
        oid, kind, size = line.split()
        if kind != 'blob':
            continue
        size = int(size)
        relative = objects[oid] or '(unnamed blob)'
        _require(size <= MAX_GITHUB_BLOB_BYTES, 'An outgoing Git blob exceeds GitHub 100 MiB: ' + relative + '. No history was rewritten or pushed.')
        if objects[oid]:
            allowed, _, reason = path_policy(relative)
            _require(allowed, 'Outgoing blob path is excluded: ' + relative + ' (' + reason + ').')
        _, content = _git(root, ['cat-file', 'blob', oid])
        _scan_secrets(gzip.GzipFile(fileobj=io.BytesIO(content)) if relative.endswith('.gz') else io.BytesIO(content), relative)
        count += 1
        largest = max(largest, size)
        if size > MAX_NEW_FILE_BYTES:
            warnings.append({'path': relative, 'bytes': size, 'reason': 'Existing historical blob above new-file 45 MiB policy; below GitHub hard limit.'})
    return {'status': 'PASS', 'outgoing_commits': len(commits), 'outgoing_blobs': count,
            'largest_blob_bytes': largest, 'large_existing_blobs': warnings}


def publish(root, plan, archive_paths=None, message='Archive EWELD source and verified experiment evidence', evidence_dir=None):
    root = Path(root).resolve()
    evidence = Path(evidence_dir) if evidence_dir else root / '.local/github_archive/' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    evidence.mkdir(parents=True, exist_ok=True)
    _require(plan.get('schema') == 'JEET_EWELD_GIT_UPLOAD_PLAN_V1' and plan['root'] == str(root), 'Upload plan belongs to a different workspace.')
    stable = {k: v for k, v in plan.items() if k != 'plan_fingerprint'}
    _require(_fingerprint(stable) == plan.get('plan_fingerprint'), 'Upload plan identity differs.')
    repo = inspect_repository(root)
    for key in ('branch', 'head', 'index_signature'):
        _require(repo[key] == plan['repository'][key], 'Git ' + key + ' changed after preparation; the current index and branch were preserved.')
    _require(repo['user_name_configured'] and repo['user_email_configured'],
             'Existing Git user.name/user.email are required before commit. Configure this repository identity locally; no identity was invented.')
    planned = {r['path'] for r in plan['files']} | set(plan['deletions'])
    if archive_paths is not None:
        for relative in archive_paths:
            _require(relative.startswith(ARCHIVE_PREFIX) and relative in planned, 'A required curated archive file is absent from the upload plan: ' + relative)
    _require(isinstance(message, str) and message.strip() and '\0' not in message, 'Commit message must be nonempty text.')
    _verify_worktree(root, plan)
    _write(evidence / 'BEFORE_PUBLISH.json', {'repository': repo, 'plan_fingerprint': plan['plan_fingerprint'],
                                           'planned_files': len(plan['files']), 'planned_deletions': plan['deletions'], 'at': _now()})
    # Fetch updates only object/FETCH_HEAD metadata; worktree and index stay as-is.
    relation = _preflight_remote(root, repo)
    _write(evidence / 'REMOTE_PREFLIGHT.json', relation)
    # Refuse newly introduced unsafe historical bytes before making a new commit.
    if repo['head']:
        _write(evidence / 'EXISTING_OUTGOING_AUDIT.json', _outgoing_audit(root, repo['head'], relation['remote_commit']))
    current = inspect_repository(root)
    _require(all(current[k] == repo[k] for k in ('branch', 'head', 'index_signature')), 'Git state changed during remote inspection; no staging was performed.')
    _verify_worktree(root, plan)
    _, index_name = _text(root, 'rev-parse', '--git-path', 'index')
    index = Path(index_name) if Path(index_name).is_absolute() else root / index_name
    if index.is_file():
        shutil.copyfile(index, evidence / 'INDEX_BEFORE_LOCAL_ONLY.bin')
    _stage(root, plan['files'], plan['deletions'])
    staged = _verify_staged_tree(root, plan)
    _verify_worktree(root, plan)
    _, stat = _git(root, ['diff', '--cached', '--stat'])
    print(stat.decode('utf-8', 'replace'), end='', flush=True)
    changed, _ = _git(root, ['diff', '--cached', '--quiet'], check=False)
    _require(changed in (0, 1), 'Cannot determine whether the staged source changed.')
    created = changed == 1
    if created:
        message_file = evidence / 'COMMIT_MESSAGE.txt'
        message_file.write_text(message.rstrip() + '\n', encoding='utf-8')
        _git(root, ['commit', '--file', str(message_file)], live=True)
    _, head = _text(root, 'rev-parse', '--verify', 'HEAD')
    # Hooks or another Git process must not add unplanned bytes to the upload.
    _verify_staged_tree(root, plan)
    _, index_tree = _text(root, 'write-tree')
    _, commit_tree = _text(root, 'rev-parse', 'HEAD^{tree}')
    _require(index_tree == commit_tree, 'Committed tree and verified index differ; upload was not attempted.')
    audit = _outgoing_audit(root, head, relation['remote_commit'])
    _write(evidence / 'OUTGOING_OBJECT_AUDIT.json', audit)
    result = {'schema': 'JEET_EWELD_GIT_PUBLISH_RECEIPT_V1', 'status': 'LOCAL_COMMIT_SAVED',
              'repository': EXPECTED_REMOTE, 'branch': repo['branch'], 'local_commit': head,
              'remote_commit': relation['remote_commit'], 'new_commit_created': created,
              'planned_files': len(plan['files']), 'planned_deletions': plan['deletions'],
              'plan_fingerprint': plan['plan_fingerprint'], 'outgoing_audit': audit,
              'index_preexisting_bytes_backup_local_only': str(evidence / 'INDEX_BEFORE_LOCAL_ONLY.bin') if index.is_file() else None,
              'push_exit_code': None, 'verified_at': None, 'force_push': False,
              'history_rewritten': False, 'pull_or_rebase_performed': False,
              'source_result_bytes_verified_in_index': True}
    _write(evidence / 'PUBLISH_RECEIPT.json', result)
    # Recheck the destination and branch immediately before network mutation.
    latest_repo = inspect_repository(root)
    _require(latest_repo['head'] == head and latest_repo['branch'] == repo['branch'], 'Local branch changed before Push; local commit was preserved.')
    print('Pushing verified EWELD source and curated results to origin/' + repo['branch'] + '.', flush=True)
    code, _ = _git(root, ['push', 'origin', 'HEAD:refs/heads/' + repo['branch']], check=False, live=True)
    result['push_exit_code'] = code
    if code != 0:
        result.update(status='LOCAL_COMMIT_SAVED_PUSH_FAILED', error='Git Push did not complete successfully. The local commit and prepared archive are preserved; rerun after resolving authentication/network/remote updates.')
    else:
        try:
            remote = _remote_head(root, repo['branch'])
            result['remote_commit'] = remote
            if remote == head:
                result.update(status='UPLOAD_VERIFIED', verified_at=_now(), uploaded_commit_present=True)
            else:
                result.update(status='VERIFICATION_PENDING', error='Push returned success, but the branch tip changed before readback. The upload is not declared verified yet.')
        except Exception as exc:
            result.update(status='VERIFICATION_PENDING', error='Push returned success; remote readback is pending: ' + _safe_message(str(exc)))
    try:
        _write(evidence / 'PUBLISH_RECEIPT.json', result)
    except Exception as exc:
        # Network completion is already known. A local file lock/disk error
        # must not erase that fact or cause a second commit on the next run.
        result['reporting_error'] = 'Publication state was established, but the final local receipt could not be saved: ' + _safe_message(str(exc))
    print(result['status'] + ' | local_commit=' + head + ' | remote_commit=' + str(result.get('remote_commit')), flush=True)
    return result
