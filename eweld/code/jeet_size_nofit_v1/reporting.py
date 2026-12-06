"""Lossless result export and an analysis-only, portable saved-input bundle.

Export never fits a model, opens an NPZ as an array, or computes a new score.
The caller owns the analysis writer lock and pauses its file logger while
making this immutable snapshot. Large mandatory tables are never omitted.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import zipfile

from .common import (assert_no_reparse, atomic_bytes, atomic_json, file_identity,
                     load_json, log, require, safe_under, sha256_file, timestamp, utc_now)
from .coordinator import NS_RELATIVE, FINAL_TABLES, EXPECTED_COUNTS


def selected_run(root):
    root = Path(root).resolve()
    pointer = safe_under(root, NS_RELATIVE + '/LATEST.json')
    if not pointer.is_file():
        return None
    current = load_json(pointer)
    run = safe_under(root, current['run_relative_path'])
    require(run.parent == safe_under(root, NS_RELATIVE + '/runs'), 'LATEST selects a path outside the no-fit run namespace.')
    contract = load_json(run / 'ANALYSIS_CONTRACT.json')
    require(contract['analysis_fingerprint'] == current['analysis_fingerprint'], 'LATEST/analysis contract identity differs.')
    return run


def _tree_files(directory):
    directory = Path(directory)
    if not directory.exists():
        return []
    assert_no_reparse(directory)
    files = []
    for path in sorted(directory.rglob('*')):
        assert_no_reparse(path)
        if path.is_file() and '__pycache__' not in path.parts and not path.name.endswith(('.pyc', '.lock')):
            # In-progress temporary data is not a committed table. Original
            # partial attempt records and failures are explicitly retained.
            if any(part == '_spool' for part in path.parts) or '.tmp-' in path.name:
                continue
            files.append(path)
    return files


def installed_files(root):
    root = Path(root).resolve()
    files = []
    for rel in ('eweld/code/jeet_size_nofit_v1', 'eweld/configs/nofit_size_factor_v1',
                'eweld/docs/nofit_size_factor_v1'):
        files.extend(_tree_files(safe_under(root, rel)))
    for name in ('SIZE_FACTOR_NOFIT.ps1', 'SIZE_FACTOR_NOFIT_COMMON.ps1'):
        path = safe_under(root, 'eweld/scripts/' + name)
        if path.is_file():
            files.append(path)
    return files


def _analysis_files(root, run):
    root = Path(root).resolve()
    namespace = safe_under(root, NS_RELATIVE)
    files = _tree_files(namespace / 'commands')
    if run is not None:
        require(Path(run).parent == namespace / 'runs', 'Only a no-fit run can be collected.')
        files.extend(_tree_files(run))
        pointer = namespace / 'LATEST.json'
        if pointer.is_file():
            files.append(pointer)
    return files


def review_recorded_result(run):
    """Verify recorded output artifacts, without recomputing scientific scores."""
    info = {'scientific_status': 'NOT_INITIALIZED', 'recorded_run_status': None,
            'recorded_execution_audit_status': 'NOT_RECORDED',
            'analysis_fingerprint': None, 'verified_evaluation_tables': [],
            'verification_issues': [], 'new_scientific_audit_by_export': False}
    if run is None:
        return info
    run = Path(run)
    try:
        contract = load_json(run / 'ANALYSIS_CONTRACT.json')
        info['analysis_fingerprint'] = contract['analysis_fingerprint']
        status = load_json(run / 'RUN_STATUS.json')
        require(status.get('analysis_fingerprint') == contract['analysis_fingerprint'],
                'RUN_STATUS belongs to a different analysis.')
        info['recorded_run_status'] = status['status']
        info['scientific_status'] = 'NOT_EVALUATED' if status['status'] == 'READY_NOT_EVALUATED' else 'INCOMPLETE'
        info['completed_units'] = status.get('completed_units')
        info['expected_units'] = 48
        audit = None
        if 'audit_relative_path' in status:
            audit_path = safe_under(run, status['audit_relative_path'])
            audit = load_json(audit_path)
            require(audit['analysis_fingerprint'] == contract['analysis_fingerprint'], 'Analysis/audit fingerprint differs.')
            info['recorded_execution_audit_status'] = audit['status']
            info['recorded_execution_audit_sha256'] = sha256_file(audit_path)
        pointer = run / 'EVALUATION_CURRENT.json'
        if pointer.is_file():
            current = load_json(pointer)
            evaluation = safe_under(run, current['relative_path'])
            if status.get('status') in ('COMPLETE', 'PARTIAL'):
                require(status.get('evaluation_relative_path') == current['relative_path'],
                        'RUN_STATUS and current evaluation directory differ.')
            mf = evaluation / 'MANIFEST.json'
            require(sha256_file(mf) == current['manifest_sha256'], 'Recorded evaluation manifest SHA differs.')
            manifest = load_json(mf)
            names = set()
            for row in manifest['files']:
                require(row['path'] not in names, 'Duplicate evaluation manifest path.')
                names.add(row['path'])
                p = safe_under(evaluation, row['path'])
                require(p.is_file() and p.stat().st_size == row['bytes'] and sha256_file(p) == row['sha256'],
                        'Evaluation artifact is missing/corrupt: ' + str(p))
            require(set(FINAL_TABLES.values()) | {'EVALUATION.json', 'SUPPORT_AUDIT.json'} <= names,
                    'A mandatory evaluation table or audit/report JSON is absent from its manifest.')
            actual_names = {p.relative_to(evaluation).as_posix() for p in _tree_files(evaluation) if p != mf}
            require(actual_names == names, 'Evaluation manifest does not cover every committed evaluation file.')
            report = load_json(evaluation / 'EVALUATION.json')
            support = load_json(evaluation / 'SUPPORT_AUDIT.json')
            require(report['analysis_fingerprint'] == contract['analysis_fingerprint'], 'Evaluation belongs to a different analysis.')
            table_index = {r['table']: r for r in report['tables']}
            require(len(table_index) == len(report['tables']) and set(table_index) == set(FINAL_TABLES),
                    'Evaluation report table matrix differs from the mandatory output matrix.')
            manifest_index = {r['path']: r for r in manifest['files']}
            for table, name in FINAL_TABLES.items():
                row = table_index[table]
                require(row['path'] == name and row['bytes'] == manifest_index[name]['bytes']
                        and row['sha256'] == manifest_index[name]['sha256']
                        and row['row_count'] == report['actual_rows'].get(table),
                        'Evaluation report table identity/count differs: ' + table)
            info['verified_evaluation_tables'] = report['tables']
            info['summary_status_counts'] = report['summary_status_counts']
            info['evaluation_status'] = report['status']
            if status['status'] == 'COMPLETE':
                require(info['recorded_execution_audit_status'] == 'PASS' and support['status'] == 'PASS'
                        and report['status'] == 'COMPLETE' and report['completed_units'] == 48
                        and report['summary_status_counts'] == {'COMPLETE': 32}, 'Recorded COMPLETE conflicts with its audit or evaluation.')
                for key, count in EXPECTED_COUNTS.items():
                    require(report['actual_rows'].get(key) == count, 'Recorded mandatory row count differs: ' + key)
                require(status['completed_units'] == audit['completed_units'] == 48 and
                        audit['actual_table_counts'] == report['actual_rows'] and not audit['failures']
                        and report['original_score_reconstruction_status'] == 'PASS'
                        and audit['original_annual_cluster_month_scores_reconstructed'] == 'PASS',
                        'Recorded COMPLETE conflicts with its unit counts or original-score reconstruction audit.')
                info['scientific_status'] = 'ANALYSIS_REPORTED_COMPLETE'
        elif status['status'] == 'COMPLETE':
            raise ValueError('Recorded COMPLETE has no current evaluation artifact.')
    except Exception as exc:
        info['scientific_status'] = 'ARTIFACT_REVIEW_REQUIRED'
        info['verification_issues'].append(str(exc))
    return info


def _bytes_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode('utf-8') + b'\n'


def _open_read_retry(path):
    """Bounded sharing-denial retry; a persistent error keeps the export failed."""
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
    raise last


def _write_archive(destination, files, extras, manifest_name, metadata):
    """Stream source bytes, verify expected SHA while writing, then reread ZIP."""
    destination = Path(destination)
    assert_no_reparse(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(not destination.exists(), 'Archive target already exists; nothing was replaced: ' + str(destination))
    temporary = destination.with_name('.' + destination.name + '.part-' + uuid.uuid4().hex)
    paths = set()
    entries = []
    try:
        with zipfile.ZipFile(temporary, 'x', allowZip64=True, compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for index, item in enumerate(files, 1):
                source, name = Path(item['source']), item['archive_path']
                relative = item['relative_path']
                require(name == 'payload/' + relative and relative and not relative.startswith('/')
                        and '\\' not in relative and ':' not in relative and
                        not any(part in ('', '.', '..') for part in relative.split('/')),
                        'Archive payload path does not match its safe manifest path: ' + name)
                require(name.casefold() not in paths and name not in extras and name != manifest_name, 'Duplicate archive path: ' + name)
                paths.add(name.casefold())
                assert_no_reparse(source)
                require(source.is_file() and source.stat().st_size == item['bytes'], 'Input size changed before packing: ' + str(source))
                zi = zipfile.ZipInfo(name)
                zi.compress_type = zipfile.ZIP_STORED if source.suffix.lower() in ('.npz', '.gz') else zipfile.ZIP_DEFLATED
                h, count = hashlib.sha256(), 0
                with _open_read_retry(source) as incoming, archive.open(zi, 'w', force_zip64=True) as outgoing:
                    for block in iter(lambda: incoming.read(1024 * 1024), b''):
                        outgoing.write(block)
                        h.update(block)
                        count += len(block)
                require(count == item['bytes'] and h.hexdigest() == item['sha256'],
                        'Input changed or differs from its frozen identity; incomplete archive is discarded: ' + str(source))
                entries.append({'path': item['relative_path'], 'bytes': count, 'sha256': h.hexdigest()})
                if index == 1 or index % 250 == 0 or index == len(files):
                    log('PACK files=' + str(index) + '/' + str(len(files)))
            extra_identities = []
            for name, content in extras.items():
                require(name.casefold() not in paths and name != manifest_name, 'Duplicate archive extra: ' + name)
                paths.add(name.casefold())
                archive.writestr(name, content)
                extra_identities.append({'path': name, 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()})
            manifest = {**metadata, 'files': entries, 'auxiliary_files': extra_identities,
                        'archive_payload_prefix': 'payload/', 'file_count': len(entries),
                        'mandatory_files_omitted_for_size': [], 'generated_at': utc_now()}
            archive.writestr(manifest_name, _bytes_json(manifest))
        # This read also checks CRC. Hash comparison verifies exactly the bytes
        # declared in both payload and auxiliary manifests, without trusting CRC alone.
        with zipfile.ZipFile(temporary) as archive:
            expected = {'payload/' + row['path']: row for row in entries}
            expected.update({row['path']: row for row in extra_identities})
            require(len(archive.namelist()) == len(expected) + 1 and set(archive.namelist()) == set(expected) | {manifest_name},
                    'Written archive entry set differs from its manifest.')
            for name, record in expected.items():
                h, count = hashlib.sha256(), 0
                with archive.open(name) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        h.update(block)
                        count += len(block)
                require(count == record['bytes'] and h.hexdigest() == record['sha256'], 'Written ZIP content verification failed: ' + name)
            require(json.loads(archive.read(manifest_name)) == manifest, 'Written ZIP manifest readback differs.')
        os.replace(temporary, destination)
        sha = sha256_file(destination)
        atomic_bytes(str(destination) + '.sha256', (sha + '  ' + destination.name + '\n').encode('ascii'))
        return {'zip_path': str(destination), 'sha256': sha, 'compressed_bytes': destination.stat().st_size,
                'payload_file_count': len(entries), 'auxiliary_file_count': len(extra_identities),
                'artifact_integrity_status': 'PASS', 'all_payloads_reopened_sha256_verified': True,
                'mandatory_files_omitted_for_size': []}
    finally:
        if temporary.exists():
            with contextlib.suppress(OSError):
                temporary.unlink()


def _pack_records(root, paths, expected=None):
    root = Path(root).resolve()
    result = {}
    for path in paths:
        path = Path(path)
        relative = path.relative_to(root).as_posix()
        record = expected[relative] if expected is not None and relative in expected else file_identity(path, root)
        result[relative] = {'source': str(path), 'relative_path': relative,
                            'archive_path': 'payload/' + relative, 'bytes': record['bytes'], 'sha256': record['sha256']}
    return [result[key] for key in sorted(result)]


def collect(root, run=None, *, command_error=None, choose_latest=True):
    started = time.perf_counter()
    root = Path(root).resolve()
    selection_error = None
    recovery_paths = []
    if run is None and choose_latest:
        try:
            run = selected_run(root)
        except Exception as exc:
            # A damaged selection/contract is itself evidence. Preserve all
            # legal no-fit run records rather than losing completed units.
            selection_error = type(exc).__name__ + ': ' + str(exc)
            namespace = safe_under(root, NS_RELATIVE)
            recovery_paths = _tree_files(namespace / 'runs')
            pointer = namespace / 'LATEST.json'
            if pointer.is_file():
                recovery_paths.append(pointer)
    elif run is None and command_error is not None:
        namespace = safe_under(root, NS_RELATIVE)
        recovery_paths = _tree_files(namespace / 'runs')
        pointer = namespace / 'LATEST.json'
        if pointer.is_file():
            recovery_paths.append(pointer)
    review = review_recorded_result(run)
    if selection_error is not None:
        review['scientific_status'] = 'ARTIFACT_REVIEW_REQUIRED'
        review['verification_issues'].append('Latest-run selection failed: ' + selection_error)
        review['selection_error_recovery_includes_all_nofit_runs'] = True
    elif run is None and recovery_paths:
        review['diagnostic_recovery_includes_all_nofit_runs'] = True
        review['recorded_run_selected'] = False
    review.update({'schema': 'JEET_EWELD_SIZE1_COLLECT_V1', 'generated_at': utc_now(),
                   'analysis_variant': 'size_factor_one', 'new_training_calls': 0, 'new_forward_calls': 0,
                   'command_error': command_error, 'omitted_text_evidence': [], 'mandatory_text_scope_complete': True,
                   'full_prediction_arrays_included': False, 'full_checkpoints_included': False,
                   'raw_or_hourly_cache_included': False, 'virtual_environment_included': False,
                   'full_analysis_resume_bundle_action': 'PackTransfer',
                   'scope': 'Post-hoc fixed-prediction single size-factor ablation; K3 primary/K5 sensitivity preserved.',
                   'limitations': ['Export verifies file identities; it does not recompute scientific scores.',
                       'The 2021 TEST has already been observed; this is not a fresh independent holdout.',
                       'No optimal n0, pure K causal effect, new main method, CI or p-value is inferred.']})
    if run is not None:
        review['selected_analysis_relative_path'] = Path(run).relative_to(root).as_posix()
    token = (review['analysis_fingerprint'] or uuid.uuid4().hex)[:10]
    target = safe_under(root, NS_RELATIVE + '/returns/JEET_R1_EWELD_SIZE_FACTOR_NOFIT_RESULT_' + timestamp() + '_' + token + '.zip')
    files = _pack_records(root, _analysis_files(root, run) + installed_files(root) + recovery_paths)
    receipt = _write_archive(target, files, {'RESULT_STATUS.json': _bytes_json(review)}, 'MANIFEST.json',
                     {'schema': 'JEET_EWELD_SIZE1_RESULT_MANIFEST_V1', 'analysis_only': True})
    receipt.update(review)
    receipt.update({'status': 'EXPORTED', 'export_wall_seconds': time.perf_counter() - started,
                    'receipt_path': str(target.with_suffix('.receipt.json'))})
    atomic_json(target.with_suffix('.receipt.json'), receipt)
    log('RETURN ZIP ' + str(target) + ' | ' + review['scientific_status'])
    log('SHA256 ' + receipt['sha256'])
    return receipt


def pack_transfer(root, authority_dir, destination=None, *, context=None):
    from .inputs import inspect_sources, transfer_files
    started = time.perf_counter()
    root = Path(root).resolve()
    context = context if context is not None else inspect_sources(root, authority_dir)
    expected = {r['relative_path']: r for r in transfer_files(context)}
    run = selected_run(root)
    paths = [safe_under(root, rel) for rel in expected]
    paths += installed_files(root) + _analysis_files(root, run)
    # These explicit dependency records are sufficient for this no-fit analysis,
    # not for resuming the original neural-model experiments.
    for path in paths:
        relative = path.relative_to(root).as_posix()
        require(not path.name.endswith(('.pt', '.pth', '.ckpt', '.lock')) and '/.venv' not in relative
                and '/inputs/' not in relative and '/cache/' not in relative,
                'Out-of-scope transfer dependency: ' + relative)
    restore = safe_under(root, 'eweld/configs/nofit_size_factor_v1/RESTORE_TRANSFER.ps1')
    require(restore.is_file(), 'Installed standalone transfer restore script is missing: ' + str(restore))
    dest = Path(destination).absolute() if destination else safe_under(root, NS_RELATIVE + '/transfers')
    assert_no_reparse(dest)
    # A destination inside original accepted source trees would violate their
    # read-only promise even though the new ZIP name is unique.
    try:
        rel_dest = dest.resolve().relative_to(root)
    except ValueError:
        rel_dest = None
    if rel_dest is not None:
        require(rel_dest == Path(NS_RELATIVE + '/transfers') or Path(NS_RELATIVE + '/transfers') in rel_dest.parents,
                'Choose the default analysis transfers folder or a destination outside the EWELD repository.')
    target = dest / ('JEET_R1_EWELD_SIZE_FACTOR_NOFIT_TRANSFER_' + timestamp() + '_' + uuid.uuid4().hex[:8] + '.zip')
    instructions = ('EWELD size-factor-one analysis-only transfer\n'
        '압축을 별도 임시 폴더에 풀고 RESTORE_TRANSFER.ps1 -Archive <원 ZIP 전체 경로> -Root D:\\jeet_eweld 를 실행하세요.\n'
        '복원은 전체 SHA 확인 후 동일 파일 재사용/새 파일 추가만 합니다. 다른 기존 파일은 덮어쓰지 않습니다.\n'
        '호환되는 Python 3.10 / numpy 1.26.4 / pandas 2.2.3 환경은 대상 PC에 따로 있어야 합니다.\n'
        '복원 후 eweld\\scripts\\SIZE_FACTOR_NOFIT.ps1 -Action Check, 이어서 -Action Resume를 실행합니다.\n'
        '원 GPU 실험의 재개용 백업이 아닙니다. no-fit 재혼합에 필요한 TEST 예측/메타데이터와 분석 상태가 들어 있습니다.\n')
    meta = {'schema': 'JEET_EWELD_SIZE1_TRANSFER_V1', 'analysis_only': True,
            'source_identity_fingerprint': context['source_identity_fingerprint'],
            'needed_saved_test_prediction_arrays_included': True, 'new_model_training_resume_supported': False,
            'raw_inputs_included': False, 'virtual_environment_included': False,
            'checkpoints_included': False, 'dev_prediction_arrays_included': False,
            'selected_analysis_relative_path': run.relative_to(root).as_posix() if run else None}
    receipt = _write_archive(target, _pack_records(root, paths, expected),
                    {'RESTORE_TRANSFER.ps1': restore.read_bytes(), 'README_TRANSFER_KO.txt': instructions.encode('utf-8-sig')},
                    'TRANSFER_MANIFEST.json', meta)
    receipt.update(meta)
    receipt.update({'status': 'TRANSFER_PACKED', 'pack_wall_seconds': time.perf_counter() - started,
                    'receipt_path': str(target.with_suffix('.receipt.json'))})
    atomic_json(target.with_suffix('.receipt.json'), receipt)
    log('TRANSFER ZIP ' + str(target))
    log('SHA256 ' + receipt['sha256'])
    return receipt
