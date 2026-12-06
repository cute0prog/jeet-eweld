"""Read completed EWELD evidence and make an immutable Git-sized snapshot.

This is an archival check of recorded completion and file identities. It does
not run a scientific audit, evaluate predictions, load models, or inspect GPUs.
Only experiment_records is written; input data and experiment output bytes are
read-only. The original no-fit writer lock is used while taking its snapshot.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import time
import uuid
import zlib

VERSION = 'JEET_EWELD_GIT_ARCHIVE_V1'
ARCHIVE_RELATIVE = 'eweld/docs/experiment_records'
GZIP_THRESHOLD = 5 * 1024 * 1024
MAX_GIT_FILE_BYTES = 45 * 1024 * 1024
SPLIT_RAW_BYTES = 32 * 1024 * 1024
MODELS = ('dlinear', 'nlinear', 'tide', 'tsmixer', 'itransformer', 'patchtst', 'nbeats', 'nhits')
SEEDS = (42, 123, 777)
FORECASTS = {
    'K3': ('eweld/results/forecast_k3_8model_v1/runs/main_v1_826ed2c65a037a1f92bd7021',
           '826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94', 240),
    'K5': ('eweld/results/forecast_spectral_k5_v1/runs/main_v1_0afc08a3ce69144de1669435',
           '0afc08a3ce69144de16694357dc78f89e4d88151c7a84fa4bd129beea39e00bb', 384),
}
NOFIT_NS = 'eweld/results/nofit_size_factor_v1'
NOFIT_TABLES = ('SIZE1_SUMMARY32.csv', 'SIZE1_SEED_SUMMARY96.csv', 'CUSTOMER.csv.gz',
    'CUSTOMER_SEED.csv.gz', 'CLUSTER_SUMMARY128.csv', 'MONTH_SUMMARY384.csv',
    'CUSTOMER_MONTH.csv.gz', 'CUSTOMER_MONTH_SEED.csv.gz', 'CONTRASTS64.csv',
    'MONTHLY_CONTRASTS768.csv', 'SEVERE_CUSTOMERS.csv.gz', 'MONTHLY_SEVERE_CASES.csv.gz',
    'SEED_MONTH_SEVERE_CASES.csv.gz', 'ACTIVATION.csv')
CONTROL_FILES = ('EXECUTION_CONTRACT.json', 'SOURCE_MANIFEST.json', 'RUN_STATUS.json',
    'EXECUTION_AUDIT.json', 'TRAIN_DEV_STATUS.json', 'TEST_SUPPORT.json', 'TEST_RELEASE_GATE.json',
    'MASTER_DECISION.json', 'TRAINING_COST.csv', 'VALIDATION_CURVE_DIAGNOSTIC.csv',
    'JOB_REGISTER.json', 'JOB_REGISTER.csv', 'BUDGET_DIAGNOSTIC.json', 'TIMING_PROJECTION.csv',
    'GLOBAL_IMPORT_COST.csv', 'WORKER_COST_ENVELOPES.csv', 'COMMAND_COST_ENVELOPES.csv',
    'K3_K5_TEST_SUPPORT_AUDIT.json', 'K3_K5_TEST_SUPPORT_AUDIT.csv', 'EVALUATION_STATUS.json',
    'INPUT_AUDIT_BEFORE_TEST.json', 'DATA_ACCESS_AUDIT_TEST.json', 'DATA_ACCESS_AUDIT_CALIBRATION.json',
    'DATA_ACCESS_AUDIT_TRAIN_DEV.json', 'CALIBRATION_DEPENDENCY_CHECK.json', 'REUSE_REGISTER.json')
REQUIRED_FORECAST_CONTROL = set(CONTROL_FILES[:8]) | {'TRAINING_COST.csv'}
TEXT_SUFFIXES = {'.csv', '.json', '.md', '.txt', '.sha256', '.svg'}


class CollectionError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise CollectionError(str(message))


def _safe(root, relative):
    root = Path(root).absolute()
    value = str(relative).replace('\\', '/')
    parts = value.split('/')
    require(value and not value.startswith('/') and not PureWindowsPath(value).drive
            and all(p not in ('', '.', '..') for p in parts), 'Unsafe relative evidence path: ' + value)
    candidate = root.joinpath(*parts)
    for p in (candidate, *candidate.parents):
        if p.exists() or p.is_symlink():
            require(not p.is_symlink() and not (getattr(p.stat(follow_symlinks=False), 'st_file_attributes', 0) & 0x400),
                    'Symlink/reparse evidence path is not supported: ' + str(p))
    require(candidate.resolve().is_relative_to(root.resolve()), 'Evidence path escaped its root: ' + value)
    return candidate


def _open_read(path):
    last = None
    for delay in (0, .1, .25, .5, 1.):
        if delay:
            time.sleep(delay)
        try:
            return Path(path).open('rb')
        except OSError as exc:
            if not (isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)):
                raise
            last = exc
    raise CollectionError('Evidence file remained inaccessible after read retries: ' + str(path)) from last


def _hash(path):
    digest = hashlib.sha256()
    count = 0
    with _open_read(path) as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            count += len(block)
    return count, digest.hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def _json_data(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def _read_json(path):
    with _open_read(path) as stream:
        return json.loads(stream.read().decode('utf-8-sig'))


def _write_new(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _write_owned(path, payload):
    path = Path(path)
    if path.is_file() and path.read_bytes() == payload:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.archive-write-' + uuid.uuid4().hex + '.tmp')
    try:
        _write_new(temporary, payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _source_provenance(root, source_files):
    """Bind the snapshot to the current Git source plan, never to Git HEAD.

    Source bytes remain at their normal repository paths. The results archive
    contains their identities rather than a second recursive copy of the repo.
    """
    rows = []
    seen = set()
    if source_files is not None:
        require(bool(source_files), 'A supplied source plan must not be empty.')
        for item in source_files:
            relative = str(item.get('path', item.get('relative_path', ''))).replace('\\', '/')
            require(relative not in seen and not relative.startswith(ARCHIVE_RELATIVE + '/'),
                    'Duplicate/recursive source identity in archive plan: ' + relative)
            seen.add(relative)
            path = _safe(root, relative)
            require(path.is_file(), 'Planned source file is absent: ' + str(path))
            size, sha = _hash(path)
            require((size, sha) == (item['bytes'], item['sha256']),
                    'Source file changed after the Git source plan was prepared: ' + relative)
            rows.append({'path': relative, 'bytes': size, 'sha256': sha})
    rows.sort(key=lambda row: row['path'])
    return {'schema': 'JEET_EWELD_ARCHIVE_SOURCE_FILES_V1',
            'status': 'CURRENT_SOURCE_IDENTITIES_VERIFIED' if source_files is not None else 'SOURCE_PLAN_NOT_PROVIDED',
            'source_fingerprint': _fingerprint(rows), 'files': rows,
            'source_storage': 'Normal repository paths in the same Git commit; source code is not duplicated in this snapshot.',
            'git_head_or_commit_in_content_identity': False}


def _verify_source_provenance(root, provenance):
    for row in provenance['files']:
        require(_hash(_safe(root, row['path'])) == (row['bytes'], row['sha256']),
                'Source file changed before snapshot sealing: ' + row['path'])


class Selection:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}
        self.source_paths = {}
        self.records = []
        self.warnings = []
        self.omissions = []

    def add(self, relative, archive_path, expected=None):
        path = _safe(self.root, relative)
        # No directory named results/runs is created in the Git archive; old
        # repository ignore rules apply recursively to such names.
        require(not any(p.lower() in ('results', 'runs', '.git', '.local', 'inputs', 'cache', 'logs')
                        for p in archive_path.replace('\\', '/').split('/')),
                'Archive projection uses an excluded directory name: ' + archive_path)
        _safe(self.root, ARCHIVE_RELATIVE + '/projection_check/' + archive_path)
        require(path.is_file(), 'Required completed experiment evidence is missing: ' + str(path))
        initial = path.stat()
        size, sha = _hash(path)
        final = path.stat()
        require(initial.st_size == final.st_size == size and initial.st_mtime_ns == final.st_mtime_ns,
                'Evidence changed while being inventoried: ' + str(path))
        if expected is not None:
            require(sha == expected['sha256'] and size == expected.get('bytes', expected.get('size', size)),
                    'Completed experiment evidence hash/size differs: ' + str(path))
        row = {'original_source_relative_path': relative.replace('\\', '/'), 'archive_path': archive_path,
               'original_bytes': size, 'original_sha256': sha}
        if archive_path in self.files:
            require(self.files[archive_path] == row, 'Conflicting archive projection: ' + archive_path)
        self.files[archive_path] = row
        previous = self.source_paths.setdefault(row['original_source_relative_path'], (size, sha))
        require(previous == (size, sha), 'Source evidence changed during collection: ' + relative)
        return path

    def json(self, relative, archive_path, expected=None):
        path = self.add(relative, archive_path, expected)
        data = _read_json(path)
        # Hash again after parsing so the parsed completion flag and archived
        # bytes cannot come from different generations during a concurrent run.
        size, digest = _hash(path)
        row = self.files[archive_path]
        require((size, digest) == (row['original_bytes'], row['original_sha256']),
                'Parsed evidence changed while being inspected: ' + relative)
        return data

    def optional(self, relative, archive_path, expected=None):
        if _safe(self.root, relative).is_file():
            return self.add(relative, archive_path, expected)
        return None


def _forecast(selection, name):
    relative, fingerprint, expected_jobs = FORECASTS[name]
    base = name + '/'
    contract = selection.json(relative + '/EXECUTION_CONTRACT.json', base + 'EXECUTION_CONTRACT.json')
    status = selection.json(relative + '/RUN_STATUS.json', base + 'RUN_STATUS.json')
    audit = selection.json(relative + '/EXECUTION_AUDIT.json', base + 'EXECUTION_AUDIT.json')
    metrics = selection.json(relative + '/evaluation/METRICS.json', base + 'evaluation/METRICS.json')
    require(contract.get('execution_fingerprint') == fingerprint and audit.get('execution_fingerprint') == fingerprint,
            name + ' is not the declared production execution: ' + relative)
    require(status.get('status') == status.get('calibration_status') == status.get('evaluation_status') == 'COMPLETE',
            name + ' recorded execution is not COMPLETE: ' + relative)
    train = status.get('train_dev', {})
    require(train.get('completed_paths') == train.get('expected_paths') == expected_jobs and
            train.get('technical_only') is False and audit.get('status') == 'PASS',
            name + ' is incomplete, technical-only, or its recorded audit is not PASS.')
    require(metrics.get('status') == 'COMPLETE' and metrics.get('primary_complete') is True and
            metrics.get('technical_only') is False and metrics.get('expected_seeds') == list(SEEDS) and
            metrics.get('role') == 'test' and metrics.get('summary_actual_rows') == 64,
            name + ' production evaluation is not complete on the declared TEST matrix.')
    keys = ('summary', 'expected_seeds', 'calibration_fingerprint', 'original_key_digest', 'files')
    require(_fingerprint({k: metrics[k] for k in keys}) == metrics.get('evaluation_fingerprint') == audit.get('evaluation_fingerprint'),
            name + ' evaluation fingerprint is not bound to its recorded audit.')
    for filename, identity in metrics['files'].items():
        require(Path(filename).suffix.lower() in TEXT_SUFFIXES or filename.endswith('.csv.gz'),
                'Unexpected evaluation payload type: ' + filename)
        selection.add(relative + '/evaluation/' + filename, base + 'evaluation/' + filename, identity)
    require({'SUMMARY_64.csv', 'SEED_SUMMARY.csv', 'CLUSTER_SUMMARY.csv', 'CUSTOMER.csv', 'CUSTOMER_SEED.csv',
             'MONTH_SUMMARY.csv', 'CUSTOMER_MONTH.csv', 'CUSTOMER_MONTH_SEED.csv', 'SUPPORT.json'}.issubset(metrics['files']),
            name + ' important evaluation table matrix is incomplete.')
    for filename in CONTROL_FILES:
        if filename in REQUIRED_FORECAST_CONTROL:
            selection.add(relative + '/' + filename, base + filename)
        else:
            selection.optional(relative + '/' + filename, base + filename)
    for subfolder in ('calibration', 'comparison_k3'):
        directory = _safe(selection.root, relative + '/' + subfolder)
        if subfolder == 'calibration':
            require((directory / 'CALIBRATION.json').is_file() and (directory / 'COEFFICIENTS.csv').is_file(),
                    name + ' original calibration evidence is missing: ' + str(directory))
        if directory.exists():
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.suffix.lower() in ('.json', '.csv', '.md'):
                    selection.add(path.relative_to(selection.root).as_posix(), base + subfolder + '/' + path.name)
    selection.records.append({'experiment': name, 'recorded_status': 'COMPLETE', 'recorded_audit_status': 'PASS',
        'source_run_relative_path': relative, 'execution_fingerprint': fingerprint,
        'archival_check': 'Recorded audit/evaluation binding and copied file hashes verified; no new scientific audit.',
        'logical_states_recorded': expected_jobs, 'summary_rows_recorded': 64})


@contextlib.contextmanager
def _nofit_lock(root):
    namespace = _safe(root, NOFIT_NS)
    if not namespace.exists():
        yield
        return
    path = _safe(root, NOFIT_NS + '/.writer.lock')
    stream = path.open('a+b')
    locked = False
    try:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as exc:
            raise CollectionError('No-fit results are being written or cannot be locked; finish that analysis before publishing: ' + str(path)) from exc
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


def _nofit(selection):
    if not _safe(selection.root, NOFIT_NS).exists():
        selection.warnings.append({'code': 'NOFIT_NOT_PRESENT', 'path': NOFIT_NS,
            'detail': 'No size-factor analysis was present on this PC; this archive does not claim to include it.'})
        return
    latest = selection.json(NOFIT_NS + '/LATEST.json', 'NOFIT_SIZE1/LATEST_SOURCE_POINTER.json')
    relative = latest['run_relative_path']
    require(relative.startswith(NOFIT_NS + '/runs/') and len(Path(relative).parts) == len(Path(NOFIT_NS).parts) + 2,
            'No-fit LATEST points outside its production analysis directory.')
    contract = selection.json(relative + '/ANALYSIS_CONTRACT.json', 'NOFIT_SIZE1/ANALYSIS_CONTRACT.json')
    status = selection.json(relative + '/RUN_STATUS.json', 'NOFIT_SIZE1/RUN_STATUS.json')
    fingerprint = contract['analysis_fingerprint']
    require(latest['analysis_fingerprint'] == status.get('analysis_fingerprint') == fingerprint and
            status.get('status') == 'COMPLETE' and status.get('completed_units') == status.get('expected_units') == 48,
            'Latest no-fit analysis is not COMPLETE on all 48 units: ' + relative)
    audit = selection.json(relative + '/' + status['audit_relative_path'], 'NOFIT_SIZE1/EXECUTION_AUDIT.json')
    require(audit.get('status') == 'PASS' and audit.get('analysis_fingerprint') == fingerprint and
            audit.get('completed_units') == 48 and not audit.get('failures'), 'No-fit recorded execution audit is not complete/PASS.')
    pointer = selection.json(relative + '/EVALUATION_CURRENT.json', 'NOFIT_SIZE1/EVALUATION_CURRENT.json')
    require(pointer['relative_path'] == status['evaluation_relative_path'], 'No-fit current evaluation differs from its final status.')
    evaluation = relative + '/' + pointer['relative_path']
    mf = selection.json(evaluation + '/MANIFEST.json', 'NOFIT_SIZE1/evaluation/ORIGINAL_MANIFEST.json',
                        {'sha256': pointer['manifest_sha256']})
    entries = {r['path']: r for r in mf['files']}
    require(len(entries) == len(mf['files']) and set(NOFIT_TABLES) | {'EVALUATION.json', 'SUPPORT_AUDIT.json'} <= set(entries),
            'No-fit current evaluation manifest is missing a mandatory table or audit.')
    for filename, identity in entries.items():
        require(Path(filename).name == filename, 'Unexpected nested no-fit evaluation artifact: ' + filename)
        selection.add(evaluation + '/' + filename, 'NOFIT_SIZE1/evaluation/' + filename, identity)
    report = _read_json(_safe(selection.root, evaluation + '/EVALUATION.json'))
    support = _read_json(_safe(selection.root, evaluation + '/SUPPORT_AUDIT.json'))
    require(report.get('status') == 'COMPLETE' and report.get('analysis_fingerprint') == fingerprint and
            report.get('completed_units') == 48 and report.get('summary_status_counts') == {'COMPLETE': 32} and
            report.get('original_score_reconstruction_status') == 'PASS' and support.get('status') == 'PASS',
            'No-fit evaluation/support does not corroborate its COMPLETE state.')
    require(audit['actual_table_counts'] == report['actual_rows'], 'No-fit audit/evaluation table counts differ.')
    for name in ('SOURCE_MANIFEST.json', 'INPUT_IDENTITIES.json', 'COEFFICIENTS128.csv'):
        selection.add(relative + '/' + name, 'NOFIT_SIZE1/' + name)
    selection.optional(relative + '/CHECK_REPORT.json', 'NOFIT_SIZE1/CHECK_REPORT.json')
    for part in ('K3', 'K5'):
        for model in MODELS:
            for seed in SEEDS:
                unit = part + '_' + model + '_seed' + str(seed)
                unit_rel = relative + '/units/' + unit
                current = selection.json(unit_rel + '/CURRENT.json', 'NOFIT_SIZE1/unit_audits/' + unit + '/CURRENT.json')
                attempt = unit_rel + '/' + current['attempt_relative_path']
                manifest = selection.json(attempt + '/UNIT_MANIFEST.json', 'NOFIT_SIZE1/unit_audits/' + unit + '/UNIT_MANIFEST.json',
                                          {'sha256': current['manifest_sha256']})
                require(manifest.get('status') == 'COMPLETE' and manifest.get('analysis_fingerprint') == fingerprint,
                        'No-fit unit is not a committed unit of this analysis: ' + unit)
                bindings = {r['path']: r for r in manifest['files']}
                require('OFFICIAL_RECONSTRUCTION_AUDIT.json' in bindings, 'No-fit unit lacks original-score reconciliation: ' + unit)
                selection.add(attempt + '/OFFICIAL_RECONSTRUCTION_AUDIT.json',
                              'NOFIT_SIZE1/unit_audits/' + unit + '/OFFICIAL_RECONSTRUCTION_AUDIT.json',
                              bindings['OFFICIAL_RECONSTRUCTION_AUDIT.json'])
    selection.records.append({'experiment': 'NOFIT_SIZE1', 'recorded_status': 'COMPLETE', 'recorded_audit_status': 'PASS',
        'source_run_relative_path': relative, 'analysis_fingerprint': fingerprint,
        'analysis_variant': 'size_factor_one', 'completed_units_recorded': 48, 'summary_rows_recorded': 32,
        'archival_check': 'Current evaluation and committed unit audit identities verified; no new prediction/scoring.'})


def _optional_supplements(selection):
    # Optional discoveries are narrow, recorded-status-aware, and never chosen
    # by modification time alone. Every unselected/incomplete scope is explicit.
    diag_root = _safe(selection.root, 'eweld/results/nofit_diagnostic_v1/runs')
    candidates = []
    if diag_root.is_dir():
        for directory in sorted(diag_root.iterdir()):
            if directory.is_dir() and (directory / 'RUN_STATUS.json').is_file():
                state = _read_json(_safe(selection.root, (directory / 'RUN_STATUS.json').relative_to(selection.root).as_posix()))
                if state.get('schema') == 'JEET_EWELD_NOFIT_STATUS_V1' and state.get('status') == 'DIAGNOSTIC_COMPLETE' and state.get('audit') == 'PASS':
                    candidates.append((state.get('at', ''), directory, state))
    if candidates:
        _, directory, state = max(candidates, key=lambda item: (item[0], item[1].name))
        rel = directory.relative_to(selection.root).as_posix()
        selection.add(rel + '/RUN_STATUS.json', 'SMAPE_DIAGNOSTIC/RUN_STATUS.json')
        snapshot = rel + '/' + state['snapshot_relative_path']
        audit = selection.json(snapshot + '/DIAGNOSTIC_AUDIT.json', 'SMAPE_DIAGNOSTIC/DIAGNOSTIC_AUDIT.json',
                               {'sha256': state['diagnostic_audit_sha256']})
        require(audit.get('status') == 'PASS' and audit.get('diagnostic_fingerprint') == state.get('diagnostic_fingerprint'),
                'sMAPE diagnostic audit identity/status differs.')
        for filename, identity in audit['outputs'].items():
            selection.add(snapshot + '/' + filename, 'SMAPE_DIAGNOSTIC/tables/' + filename, identity)
        for name in ('DIAGNOSTIC_SPEC.json', 'SOURCE_INSPECTION.json', 'SOURCE_LOCATOR.json', 'SHARED_INPUTS.json'):
            selection.optional(rel + '/' + name, 'SMAPE_DIAGNOSTIC/' + name)
        selection.records.append({'experiment': 'SMAPE_DIAGNOSTIC', 'recorded_status': state['status'],
                                  'recorded_audit_status': 'PASS', 'source_run_relative_path': rel,
                                  'diagnostic_fingerprint': state['diagnostic_fingerprint']})
    else:
        selection.omissions.append({'scope': 'SMAPE_DIAGNOSTIC', 'reason': 'No recorded complete diagnostic with PASS audit was found.',
                                    'searched_relative_path': 'eweld/results/nofit_diagnostic_v1/runs'})

    cluster_root = _safe(selection.root, 'eweld/results/clustering_compare')
    candidates = []
    if cluster_root.is_dir():
        for directory in sorted(cluster_root.iterdir()):
            if directory.is_dir() and (directory / 'RESULT.json').is_file() and (directory / 'AUDIT.json').is_file():
                state = _read_json(_safe(selection.root, (directory / 'RESULT.json').relative_to(selection.root).as_posix()))
                audit = _read_json(_safe(selection.root, (directory / 'AUDIT.json').relative_to(selection.root).as_posix()))
                if state.get('schema') == 'JEET_EWELD_CLUSTER_COMPARE_V1' and state.get('status') == 'COMPARISON_COMPLETE_PENDING_MASTER_REVIEW' and audit.get('status') == 'PASS':
                    candidates.append((state.get('started_utc', ''), directory, state))
    if candidates:
        _, directory, state = max(candidates, key=lambda item: (item[0], item[1].name))
        rel = directory.relative_to(selection.root).as_posix()
        evidence = selection.json(rel + '/EVIDENCE_MANIFEST.json', 'CLUSTER_COMPARE/EVIDENCE_MANIFEST.json')
        bindings = evidence['files']
        require(isinstance(bindings, dict) and {'RESULT.json', 'AUDIT.json', 'COMPARISON_POLICY.json',
                'tables/primary_summary.csv', 'tables/customer_memberships_seed42.csv',
                'tables/memberships_all_seeds.csv'} <= set(bindings),
                'Completed clustering review manifest lacks required grouping evidence: ' + rel)
        top_names = {'RESULT.json', 'AUDIT.json', 'COMPARISON_POLICY.json', 'MASTER_DECISION_TEMPLATE.json',
                     'MASTER_REVIEW_KO.md', 'PROMPT_TO_MASTER_KO.txt', 'REPORT_KO.md', 'REPORT.md', 'REPORT.html'}
        # These are scientific grouping summaries and figures. Original profile
        # input copies, runtime/Git context and console logs are intentionally excluded.
        for filename, identity in sorted(bindings.items()):
            parts = Path(filename).parts
            scientific_subfolder = parts[0] in ('tables', 'assignments', 'diagnostics', 'figures')
            if filename in top_names or (scientific_subfolder and Path(filename).suffix.lower() in {'.csv', '.json', '.md', '.png', '.svg'}):
                # Preserve the original HTML bytes as inert text within the
                # uploader's curated text-file policy. Source identity remains
                # the original REPORT.html in the source-to-archive mapping.
                projected = filename + '.txt' if filename.endswith('.html') else filename
                selection.add(rel + '/' + filename, 'CLUSTER_COMPARE/' + projected, identity)
        checked_state = _read_json(_safe(selection.root, rel + '/RESULT.json'))
        checked_audit = _read_json(_safe(selection.root, rel + '/AUDIT.json'))
        require(checked_state == state and checked_audit.get('status') == 'PASS',
                'Clustering review changed while its archive was selected: ' + rel)
        selection.records.append({'experiment': 'CLUSTER_COMPARE', 'recorded_status': state['status'],
            'recorded_audit_status': 'PASS', 'source_run_relative_path': rel,
            'scientific_scope': 'Grouping review only; this archive does not relabel algorithm robustness or activate a partition.'})
    else:
        selection.omissions.append({'scope': 'CLUSTER_COMPARE', 'reason': 'No recorded complete grouping review with PASS audit was found.',
                                    'searched_relative_path': 'eweld/results/clustering_compare'})

    prep = _safe(selection.root, '.local/CURRENT_PREPARATION.json')
    if prep.is_file():
        state = _read_json(prep)
        if state.get('status') == 'PREPARATION_READY' and state.get('data_and_structure_ready') is True:
            selection.add('.local/CURRENT_PREPARATION.json', 'PREP_METADATA/CURRENT_PREPARATION_REFERENCE.json')
            relative = state['preparation_relative_path']
            require(relative.startswith('eweld/cache/preparation/'), 'Preparation pointer is outside the known preparation cache.')
            prep_manifest = selection.json(relative + '/preparation_manifest.json', 'PREP_METADATA/preparation_manifest.json')
            require(prep_manifest.get('status') == 'COMPLETE' and
                    prep_manifest.get('preparation_fingerprint') == state.get('preparation_fingerprint'),
                    'Ready preparation reference differs from its completed manifest: ' + relative)
            for name in ('preparation_identity.json', 'preparation_summary.json', 'cohort.csv'):
                require(name in prep_manifest['artifacts_sha256'], 'Preparation manifest lacks required metadata: ' + name)
                selection.add(relative + '/' + name, 'PREP_METADATA/' + name,
                              {'sha256': prep_manifest['artifacts_sha256'][name]})
            partition = selection.json(relative + '/partition/partition_summary.json', 'PREP_METADATA/partition/partition_summary.json')
            require(partition.get('status') == 'READY' and partition.get('partition_fingerprint') == state.get('partition_fingerprint'),
                    'Ready preparation reference differs from its partition summary: ' + relative)
            for name in ('membership.csv', 'stability_diagnostics.json'):
                require(name in partition['artifacts_sha256'], 'Partition manifest lacks grouping evidence: ' + name)
                selection.add(relative + '/partition/' + name, 'PREP_METADATA/partition/' + name,
                              {'sha256': partition['artifacts_sha256'][name]})
            selection.records.append({'experiment': 'PREPARATION', 'recorded_status': 'PREPARATION_READY',
                'portable_preparation_fingerprint': state.get('portable_preparation_fingerprint'),
                'source_preparation_relative_path': relative,
                'scientific_scope': 'Existing preparation identity/cohort/membership metadata only; raw/hourly/W168 value arrays excluded.'})
        else:
            selection.omissions.append({'scope': 'PREPARATION', 'reason': 'Current preparation is not recorded READY.'})
    else:
        selection.omissions.append({'scope': 'PREPARATION', 'reason': 'No CURRENT_PREPARATION metadata is present.'})


def _copy_gzip(source, destination, expected, compress):
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest, count = hashlib.sha256(), 0
    with _open_read(source) as incoming, destination.open('xb') as target:
        output = gzip.GzipFile(filename='', mode='wb', fileobj=target, compresslevel=6, mtime=0) if compress else target
        try:
            for block in iter(lambda: incoming.read(1024 * 1024), b''):
                output.write(block); digest.update(block); count += len(block)
        finally:
            if compress:
                output.close()
        target.flush(); os.fsync(target.fileno())
    require((count, digest.hexdigest()) == (expected['original_bytes'], expected['original_sha256']),
            'Evidence changed during archive copy: ' + str(source))


def _archive_one(selection, row, draft):
    source = _safe(selection.root, row['original_source_relative_path'])
    compress = row['original_bytes'] >= GZIP_THRESHOLD and source.suffix.lower() not in ('.gz', '.png')
    relative = row['archive_path'] + ('.gz' if compress else '')
    target = _safe(draft, relative)
    _copy_gzip(source, target, row, compress)
    outputs = []
    if target.stat().st_size <= MAX_GIT_FILE_BYTES:
        size, sha = _hash(target)
        outputs.append({'path': relative, 'bytes': size, 'sha256': sha,
                        'encoding': 'gzip-original-bytes' if compress else 'unchanged-original-bytes'})
    else:
        # The temporary oversized copy is our own draft, never an original.
        target.unlink()
        digest, count = hashlib.sha256(), 0
        with _open_read(source) as stream:
            part = 0
            while True:
                block = stream.read(SPLIT_RAW_BYTES)
                if not block:
                    break
                part += 1
                name = row['archive_path'] + '.part' + str(part).zfill(4) + '.gz'
                out = _safe(draft, name)
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open('xb') as fileobj, gzip.GzipFile(filename='', mode='wb', fileobj=fileobj, compresslevel=6, mtime=0) as zipper:
                    zipper.write(block)
                size, sha = _hash(out)
                require(size <= MAX_GIT_FILE_BYTES, 'Split member exceeds the configured Git limit: ' + name)
                outputs.append({'path': name, 'bytes': size, 'sha256': sha, 'encoding': 'gzip-original-byte-part',
                                'part': part, 'original_part_bytes': len(block), 'original_part_sha256': hashlib.sha256(block).hexdigest()})
                digest.update(block); count += len(block)
        require((count, digest.hexdigest()) == (row['original_bytes'], row['original_sha256']), 'Source changed during split archive: ' + str(source))
        descriptor = row['archive_path'] + '.parts.json'
        _write_new(_safe(draft, descriptor), _json_data({'schema': 'JEET_GIT_ARCHIVE_PARTS_V1',
            'original_source_relative_path': row['original_source_relative_path'], 'original_bytes': count,
            'original_sha256': digest.hexdigest(), 'parts': outputs,
            'reassemble': 'Decompress each part in numeric order and concatenate the decompressed bytes; verify original SHA256. Parts are byte slices, not standalone CSV files.'}))
        size, sha = _hash(_safe(draft, descriptor))
        outputs.append({'path': descriptor, 'bytes': size, 'sha256': sha, 'encoding': 'split-reassembly-manifest'})
    # Independent decode verifies archive representations, not only compressed CRC.
    digest, count = hashlib.sha256(), 0
    data_members = [p for p in outputs if p['encoding'] != 'split-reassembly-manifest']
    for member in data_members:
        p = _safe(draft, member['path'])
        opener = gzip.open if member['encoding'].startswith('gzip') else open
        with opener(p, 'rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block); count += len(block)
    require((count, digest.hexdigest()) == (row['original_bytes'], row['original_sha256']), 'Archived evidence failed decoded SHA verification: ' + row['archive_path'])
    return {**row, 'outputs': outputs, 'decoded_original_verified': True}


def verify_snapshot(snapshot, expected_id=None):
    snapshot = Path(snapshot)
    manifest = _read_json(snapshot / 'MANIFEST.json')
    require(manifest.get('schema') == 'JEET_EWELD_IMPORTANT_RESULTS_MANIFEST_V1', 'Existing snapshot has an unrecognized manifest.')
    if expected_id:
        require(manifest.get('content_id') == expected_id, 'Existing immutable snapshot has a different identity.')
    expected = {r['path']: r for r in manifest['files']}
    require(len(expected) == len(manifest['files']), 'Duplicate archive manifest path.')
    actual = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob('*') if p.is_file()}
    require(actual == set(expected) | {'MANIFEST.json'}, 'Existing snapshot entry set differs; no overwrite is permitted.')
    for name, row in expected.items():
        path = _safe(snapshot, name)
        size, sha = _hash(path)
        require(size <= MAX_GIT_FILE_BYTES and (size, sha) == (row['bytes'], row['sha256']), 'Immutable archive is missing or changed: ' + str(path))
    return manifest


def collect(root, work_dir, source_files=None):
    """Return verified stage_paths; no Git operation or credential read occurs."""
    root, work_dir = Path(root).resolve(), Path(work_dir).resolve()
    require(root.is_dir(), 'EWELD root is absent: ' + str(root))
    work_dir.mkdir(parents=True, exist_ok=True)
    selection = Selection(root)
    draft = work_dir / ('result_snapshot_draft_' + uuid.uuid4().hex[:12])
    draft.mkdir(exist_ok=False)
    try:
        provenance = _source_provenance(root, source_files)
        with _nofit_lock(root):
            for name in ('K3', 'K5'):
                print('ARCHIVE CHECK ' + name + ' completed evidence', flush=True)
                _forecast(selection, name)
            print('ARCHIVE CHECK no-fit and optional supplementary records', flush=True)
            _nofit(selection)
            _optional_supplements(selection)
            source_rows = [selection.files[key] for key in sorted(selection.files)]
            policy = {'version': VERSION, 'gzip_threshold': GZIP_THRESHOLD, 'max_file_bytes': MAX_GIT_FILE_BYTES,
                      'split_original_bytes': SPLIT_RAW_BYTES, 'gzip_mtime': 0, 'gzip_filename': '',
                      'gzip_compresslevel': 6, 'zlib_version': zlib.ZLIB_RUNTIME_VERSION,
                      'lossless_metric_files': True, 'raw_arrays_checkpoints_environment_logs_included': False}
            content_id = _fingerprint({'source_files': source_rows, 'source_provenance': provenance, 'records': selection.records,
                                       'optional_omissions': selection.omissions, 'warnings': selection.warnings, 'policy': policy})
            archive_base = _safe(root, ARCHIVE_RELATIVE)
            snapshot = _safe(root, ARCHIVE_RELATIVE + '/snapshot_' + content_id[:20])
            reused = snapshot.exists()
            if reused:
                manifest = verify_snapshot(snapshot, content_id)
                require(manifest['source_files'] == source_rows, 'Immutable archive source list differs from current evidence.')
                require(_read_json(snapshot / 'SOURCE_FILES.json') == provenance,
                        'Immutable archive source provenance differs from current source plan.')
                _verify_source_provenance(root, provenance)
                print('ARCHIVE REUSED VERIFIED ' + snapshot.name, flush=True)
                shutil.rmtree(draft)
            else:
                mappings = []
                for index, row in enumerate(source_rows, 1):
                    mappings.append(_archive_one(selection, row, draft))
                    if index == 1 or index % 25 == 0 or index == len(source_rows):
                        print('ARCHIVE COPIED ' + str(index) + '/' + str(len(source_rows)), flush=True)
                # Verify source files again after all transformations; mutable
                # completion flags cannot silently change while an archive is built.
                for row in source_rows:
                    require(_hash(_safe(root, row['original_source_relative_path'])) == (row['original_bytes'], row['original_sha256']),
                            'Original evidence changed before snapshot sealing: ' + row['original_source_relative_path'])
                _verify_source_provenance(root, provenance)
                index_data = {'schema': 'JEET_EWELD_IMPORTANT_RESULTS_INDEX_V1', 'content_id': content_id,
                    'status': 'ARCHIVED_VERIFIED', 'scope': 'Source recorded result completion and byte identities; no new scientific audit.',
                    'records': selection.records, 'warnings': selection.warnings, 'optional_omissions': selection.omissions,
                    'policy': policy, 'source_to_archive': mappings,
                    'source_provenance': {'path': 'SOURCE_FILES.json', 'status': provenance['status'],
                                          'source_fingerprint': provenance['source_fingerprint'], 'file_count': len(provenance['files'])},
                    'excluded_scopes': ['Raw input/hourly/window data and full pointwise NPZ', 'Model checkpoints and virtual environments',
                        'Per-attempt intermediate streams and console/Git/authentication logs', 'Compact/full return ZIP containers (their important file contents are archived instead)'],
                    'restore_scope': 'Important results and audit evidence only. This snapshot is not a full model/no-fit execution resume bundle.'}
                _write_new(draft / 'INDEX.json', _json_data(index_data))
                _write_new(draft / 'SOURCE_FILES.json', _json_data(provenance))
                names = ', '.join(r['experiment'] for r in selection.records)
                readme = ('# EWELD 중요 실험 결과 보존\n\n'
                    '이 폴더는 완료 상태와 파일 해시를 확인한 결과 스냅샷입니다. 새 학습·예측·과학적 평가를 수행하지 않았습니다.\n\n'
                    '**포함 범위:** ' + names + '\n\n'
                    '원 경로·완료 상태·fingerprint·파일 SHA와 압축 대응표는 INDEX.json에 있습니다. MANIFEST.json은 이 폴더의 모든 보존 파일을 검증합니다. SOURCE_FILES.json은 같은 커밋에 저장하는 현재 소스코드의 파일 해시를 기록합니다.\n\n'
                    '큰 CSV/JSON은 원 바이트를 손실 없이 gzip 압축했습니다. 여러 .partNNNN.gz가 있으면 각 파일을 숫자 순서대로 해제한 바이트를 연결한 뒤 .parts.json의 원 SHA256을 확인하십시오. CSV 행을 일부 제거하지 않았습니다.\n\n'
                    '이 스냅샷에는 raw 데이터·전체 점별 예측 배열·모델 checkpoint·가상환경·인증/콘솔 로그가 없습니다. 실험을 다른 PC에서 재개하려면 별도 PackTransfer 또는 전체 작업 백업을 사용합니다.\n\n'
                    'K3는 주 외부 결과, K5는 사후 민감도, size1은 이미 관찰한 TEST에서 저장 예측을 고정한 단일 구성요소 절제라는 기존 해석을 유지합니다.\n')
                _write_new(draft / 'README_KO.md', readme.encode('utf-8'))
                files = []
                for p in sorted(draft.rglob('*')):
                    if p.is_file():
                        size, sha = _hash(p)
                        require(size <= MAX_GIT_FILE_BYTES, 'Archive metadata exceeds the Git-sized file limit: ' + str(p))
                        files.append({'path': p.relative_to(draft).as_posix(), 'bytes': size, 'sha256': sha})
                manifest = {'schema': 'JEET_EWELD_IMPORTANT_RESULTS_MANIFEST_V1', 'content_id': content_id,
                    'source_files': source_rows, 'source_fingerprint': provenance['source_fingerprint'], 'files': files,
                    'scientific_audit_performed_by_archiver': False, 'raw_original_files_modified': False}
                _write_new(draft / 'MANIFEST.json', _json_data(manifest))
                verify_snapshot(draft, content_id)
                archive_base.mkdir(parents=True, exist_ok=True)
                require(not snapshot.exists(), 'Snapshot appeared concurrently; original draft was preserved.')
                # A single uploader owns the workspace lock. Rename only on
                # the same volume; never fall back to merging into an existing
                # snapshot directory, even if a concurrent path appears.
                require(draft.stat().st_dev == archive_base.stat().st_dev,
                        'Archive work_dir must be on the same volume as the EWELD repository; draft preserved.')
                os.rename(draft, snapshot)
                verify_snapshot(snapshot, content_id)
            archive_base.mkdir(parents=True, exist_ok=True)
            attributes = archive_base / '.gitattributes'
            expected_attributes = b'* -text\n'
            require(not attributes.exists() or attributes.read_bytes() == expected_attributes,
                    'Existing experiment_records/.gitattributes differs; nothing will overwrite it.')
            if not attributes.exists():
                _write_new(attributes, expected_attributes)
            latest = archive_base / 'LATEST.json'
            if latest.exists():
                require(_read_json(latest).get('schema') == 'JEET_EWELD_IMPORTANT_RESULTS_LATEST_V1',
                        'Existing archive LATEST is not owned by this uploader.')
            pointer = {'schema': 'JEET_EWELD_IMPORTANT_RESULTS_LATEST_V1', 'content_id': content_id,
                'snapshot_relative_path': snapshot.relative_to(root).as_posix(),
                'manifest_sha256': _hash(snapshot / 'MANIFEST.json')[1],
                'records': [{'experiment': r['experiment'], 'recorded_status': r['recorded_status']} for r in selection.records]}
            _write_owned(latest, _json_data(pointer))
            paths = [p.relative_to(root).as_posix() for p in sorted(snapshot.rglob('*')) if p.is_file()]
            paths.extend([attributes.relative_to(root).as_posix(), latest.relative_to(root).as_posix()])
            result = {'status': 'ARCHIVED_VERIFIED', 'snapshot_relative_path': snapshot.relative_to(root).as_posix(),
                'content_id': content_id, 'stage_paths': paths, 'records': selection.records,
                'omitted_optional': selection.omissions, 'warnings': selection.warnings,
                'manifest_sha256': pointer['manifest_sha256'], 'reused_existing_snapshot': reused,
                'source_fingerprint': provenance['source_fingerprint'], 'planned_source_file_count': len(provenance['files']),
                'source_file_count': len(source_rows), 'archived_file_count': len(paths),
                'total_bytes': sum(_safe(root, p).stat().st_size for p in paths),
                'git_commit_or_push_performed': False, 'new_scientific_audit_performed': False}
            _write_new(work_dir / ('COLLECTION_' + uuid.uuid4().hex[:12] + '.json'), _json_data(result))
            return result
    except BaseException as exc:
        failure = {'status': 'FAILED', 'error_type': type(exc).__name__, 'error': str(exc),
                   'draft_preserved': str(draft) if draft.exists() else None,
                   'git_commit_or_push_performed': False, 'original_result_files_modified': False}
        with contextlib.suppress(Exception):
            _write_new(work_dir / ('COLLECTION_FAILURE_' + uuid.uuid4().hex[:12] + '.json'), _json_data(failure))
        raise
