"""One-command source/result preparation, ordinary commit, push and readback."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import zipfile

from .common import (ArchiveError, assert_plain, atomic_bytes, atomic_json, install_helper,
                     log, now, read_json, require, safe_path, sha256, stamp, writer_lock)
from . import collector, publisher

EXPECTED_REPOSITORY = 'cute0prog/jeet-eweld'


class Tee:
    def __init__(self, console, path):
        self.console, self.path = console, Path(path)
        self.file = self.path.open('a', encoding='utf-8', newline='')
        self.paused = False

    def write(self, text):
        result = self.console.write(text)
        if not self.paused:
            self.file.write(text)
            self.file.flush()
        return result

    def flush(self):
        self.console.flush()
        if not self.paused:
            self.file.flush()

    @property
    def encoding(self):
        return 'utf-8'

    def isatty(self):
        return False

    @contextlib.contextmanager
    def snapshot(self):
        self.flush()
        self.file.close()
        self.paused = True
        try:
            yield
        finally:
            self.file = self.path.open('a', encoding='utf-8', newline='')
            self.paused = False

    def close(self):
        self.file.close()


def _source_only(plan):
    return sorted([{'path': r['path'], 'bytes': r['bytes'], 'sha256': r['sha256']}
                   for r in plan['files'] if r['kind'] == 'source'], key=lambda r: r['path'])


def _stable_sources(before, after):
    require(_source_only(before) == _source_only(after),
            'Experiment source changed while collecting results. The prepared result snapshot was retained; rerun to prepare a consistent source/result pair.')
    first = sorted(p for p in before['deletions'] if not p.startswith(publisher.ARCHIVE_PREFIX))
    second = sorted(p for p in after['deletions'] if not p.startswith(publisher.ARCHIVE_PREFIX))
    require(first == second, 'Source deletion state changed while collecting results; no commit was requested.')
    for key in ('head', 'branch', 'index_signature'):
        require(before['repository'][key] == after['repository'][key],
                'Git ' + key + ' changed while collecting results; rerun after the other Git operation finishes.')


def _evidence_zip(root, directory):
    """Share only small operation records; drafts and the saved index stay local."""
    files = []
    for path in sorted(directory.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(directory).as_posix()
        if any(part.startswith('result_snapshot_draft_') for part in path.parts) or 'LOCAL_ONLY' in path.name:
            continue
        if path.suffix.lower() not in ('.json', '.txt', '.md') or '.tmp-' in path.name:
            continue
        files.append((path, relative))
    target = directory.parent / ('JEET_EWELD_GITHUB_UPLOAD_REPORT_' + directory.name + '.zip')
    require(not target.exists(), 'An operation evidence ZIP already exists: ' + str(target))
    manifest = {'schema': 'JEET_GITHUB_ARCHIVE_OPERATION_MANIFEST_V1',
                'generated_at': now(), 'files': [], 'draft_payloads_and_saved_git_index_excluded': True,
                'purpose': 'Git publication operation evidence; not the experimental result archive.'}
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, name in files:
            data = path.read_bytes()
            archive.writestr(name, data)
            manifest['files'].append({'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        archive.writestr('MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))
    with zipfile.ZipFile(target) as archive:
        require(archive.testzip() is None, 'Operation report ZIP CRC check failed.')
        for row in manifest['files']:
            require(hashlib.sha256(archive.read(row['path'])).hexdigest() == row['sha256'], 'Operation report SHA check failed.')
    digest = sha256(target)
    atomic_bytes(str(target) + '.sha256', (digest + '  ' + target.name + '\n').encode('ascii'))
    return {'zip_path': str(target), 'sha256': digest, 'bytes': target.stat().st_size,
            'artifact_integrity_status': 'PASS', 'operation_records': len(files)}


def _prior_receipt(root):
    path = root / '.local/github_archive_v1/LAST_PUBLISH.json'
    if path.is_file():
        return read_json(path)
    return None


def run_action(root, action, message, package, report_dir, tee):
    started = time.perf_counter()
    report = {'schema': 'JEET_EWELD_GITHUB_ARCHIVE_REPORT_V1', 'started_at': now(),
              'action': action, 'root': str(root), 'expected_repository': EXPECTED_REPOSITORY,
              'status': 'STARTING', 'upload_verified': False, 'new_training': 0,
              'model_inference': 0, 'gpu_process_check': False, 'error': None,
              'original_experiment_results_modified': False,
              'report_directory': str(report_dir)}
    atomic_json(report_dir / 'REQUEST.json', report)
    code = 1
    try:
        log('START ' + action + ' | repository=' + EXPECTED_REPOSITORY + ' | Root=' + str(root))
        repo = publisher.inspect_repository(root)
        report['repository_before'] = repo
        atomic_json(report_dir / 'REPOSITORY_BEFORE.json', repo)
        if action == 'Status':
            report.update({'status': 'LOCAL_STATUS_ONLY', 'repository': repo,
                           'previous_publish_receipt': _prior_receipt(root),
                           'remote_rechecked_by_this_command': False,
                           'source_or_result_install_performed': False})
            pointer = root / 'eweld/docs/experiment_records/LATEST.json'
            if pointer.is_file():
                report['latest_result_archive'] = read_json(pointer)
            code = 0
        else:
            log('Preserving this publication helper under tools/github_archive_v1.')
            report['helper_installation'] = install_helper(root, package)
            atomic_json(report_dir / 'HELPER_INSTALLATION.json', report['helper_installation'])
            log('Planning explicit experiment source files.')
            before = publisher.plan_sources(root)
            atomic_json(report_dir / 'SOURCE_PLAN_BEFORE.json', before)
            log('Collecting completed K3/K5 and available completed no-fit result evidence.')
            archived = collector.collect(root, report_dir, source_files=_source_only(before))
            report['archive'] = archived
            atomic_json(report_dir / 'ARCHIVE.json', archived)
            after = publisher.plan_sources(root)
            _stable_sources(before, after)
            atomic_json(report_dir / 'UPLOAD_PLAN.json', after)
            report['planned_file_count'] = len(after['files'])
            report['planned_source_file_count'] = sum(r['kind'] == 'source' for r in after['files'])
            report['planned_archive_file_count'] = sum(r['kind'] == 'archive' for r in after['files'])
            report['planned_total_bytes'] = sum(r['bytes'] for r in after['files'])
            report['source_files_deleted_in_worktree'] = after['deletions']
            report['archive_relative_path'] = archived['snapshot_relative_path']
            log('PREPARED source files=' + str(report['planned_source_file_count']) +
                ' | result/archive files=' + str(report['planned_archive_file_count']))
            log('RESULT ARCHIVE ' + archived['snapshot_relative_path'])
            if action == 'Prepare':
                report.update({'status': 'PREPARED_NOT_UPLOADED', 'git_index_modified': False,
                               'git_commit_created': False, 'network_used': False})
                code = 0
            elif action == 'Publish':
                log('Saving a local commit and uploading the current branch to GitHub.')
                publication = publisher.publish(root, after, archive_paths=archived['stage_paths'],
                    message=message, evidence_dir=report_dir / 'publish')
                report['publication'] = publication
                report['status'] = publication['status']
                report['upload_verified'] = publication['status'] == 'UPLOAD_VERIFIED'
                report['git_commit_created'] = publication.get('new_commit_created', False)
                report['remote_rechecked_by_this_command'] = publication['status'] in ('UPLOAD_VERIFIED', 'VERIFICATION_PENDING')
                code = 0 if report['upload_verified'] else (2 if publication['status'] == 'VERIFICATION_PENDING' else 1)
                if publication.get('reporting_error'):
                    report['publication_reporting_error'] = publication['reporting_error']
                    if report['upload_verified']:
                        report['status'] = 'UPLOAD_VERIFIED_REPORTING_FAILED'
                        report['reporting_error_after_verified_upload'] = True
                    code = 1
                atomic_json(root / '.local/github_archive_v1/LAST_PUBLISH.json', {
                    'schema': 'JEET_EWELD_LAST_PUBLISH_V1', 'at': now(),
                    'report_relative_path': (report_dir / 'REPORT.json').relative_to(root).as_posix(),
                    'archive_relative_path': archived['snapshot_relative_path'], **publication})
                if report['upload_verified']:
                    log('UPLOAD_VERIFIED | commit=' + publication['local_commit'] +
                        ' | remote=' + publication['remote_commit'])
                    branch = repo['branch']
                    report['repository_url'] = 'https://github.com/' + EXPECTED_REPOSITORY
                    report['commit_url'] = report['repository_url'] + '/commit/' + publication['local_commit']
                    log('GitHub commit: ' + report['commit_url'])
                else:
                    log(publication['status'] + ' | the prepared snapshot and local commit are preserved.')
            else:
                raise ArchiveError('Unknown action: ' + action)
    except (Exception, KeyboardInterrupt) as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        # Publisher errors already redact token-shaped values and credential URLs.
        message_safe = publisher._safe_message(str(exc))
        verified = report.get('publication', {}).get('status') == 'UPLOAD_VERIFIED'
        report.update({'status': 'UPLOAD_VERIFIED_REPORTING_FAILED' if verified else ('INTERRUPTED' if code == 130 else 'FAILED'),
                       'error': {'type': type(exc).__name__, 'message': message_safe,
                                 'traceback': publisher._safe_message(traceback.format_exc())},
                       'upload_verified': verified, 'reporting_error_after_verified_upload': verified,
                       'existing_results_and_commits_preserved': True})
        log(report['status'] + ': ' + message_safe)
        with contextlib.suppress(Exception):
            report['repository_after_error'] = publisher.inspect_repository(root)
        atomic_json(report_dir / 'FAILURE.json', report['error'])
    finally:
        report['finished_at'] = now()
        report['wall_seconds'] = time.perf_counter() - started
        report['final_exit_code'] = code
        atomic_json(report_dir / 'REPORT.json', report)
        try:
            with tee.snapshot():
                evidence = _evidence_zip(root, report_dir)
            report['evidence_zip'] = evidence
            atomic_json(report_dir / 'REPORT.json', report)
            log('OPERATION REPORT ZIP ' + evidence['zip_path'])
            log('SHA256 ' + evidence['sha256'])
        except Exception as exc:
            report['evidence_zip_error'] = publisher._safe_message(str(exc))
            if code == 0:
                code = 1
            report['final_exit_code'] = code
            atomic_json(report_dir / 'REPORT.json', report)
            log('Operation report ZIP could not be completed: ' + report['evidence_zip_error'])
        log('GITHUB ARCHIVE ' + action + ' | status=' + report['status'] + ' | exit=' + str(code))
    return code, report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Archive important EWELD results and publish source through the existing local Git repository.')
    parser.add_argument('--root', default='D:\\jeet_eweld')
    parser.add_argument('--action', choices=('Prepare', 'Publish', 'Status'), default='Publish')
    parser.add_argument('--expected-repository', default=EXPECTED_REPOSITORY)
    parser.add_argument('--message', default='Archive EWELD experiment source and audited result summaries')
    args = parser.parse_args(argv)
    original_out, original_error = sys.stdout, sys.stderr
    tee = None
    try:
        require(args.expected_repository == EXPECTED_REPOSITORY, 'This helper is scoped to cute0prog/jeet-eweld.')
        root = Path(args.root).absolute()
        require(root.is_dir(), 'Existing workspace is missing: ' + str(root))
        assert_plain(root)
        package = Path(__file__).resolve().parents[2]
        directory = safe_path(root, '.local/logs/github_archive_v1/' + stamp())
        with writer_lock(safe_path(root, '.local/locks/github_archive_v1.lock')):
            directory.mkdir(parents=True, exist_ok=False)
            tee = Tee(original_out, directory / 'CONSOLE.txt')
            sys.stdout = sys.stderr = tee
            code, _ = run_action(root, args.action, args.message, package, directory, tee)
            return code
    except (Exception, KeyboardInterrupt) as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        print('Git archive launcher failure: ' + publisher._safe_message(str(exc)), file=original_error, flush=True)
        return code
    finally:
        sys.stdout, sys.stderr = original_out, original_error
        if tee is not None:
            tee.close()


if __name__ == '__main__':
    raise SystemExit(main())
