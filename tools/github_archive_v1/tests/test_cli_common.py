"""Local fixture tests for helper installation, locks and CLI orchestration.

No real GitHub request, user workspace, model or Windows execution is involved.
Publisher network states are mocked here; separate publisher tests use native
Git repositories to verify the Git operations themselves.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'payload'))
from jeet_git_archive import cli, common


def make_package(directory):
    directory = Path(directory)
    records = []
    for name, data in [('README_KO.md', b'# Synthetic helper\n'),
                       ('payload/jeet_git_archive/example.py', b'VALUE = 1\n')]:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        records.append({'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    common.atomic_json(directory / 'PACKAGE_MANIFEST.json', {'files': records})
    return directory, records


class CommonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / 'workspace'
        self.root.mkdir()
        self.package, self.records = make_package(self.base / 'package')

    def tearDown(self):
        self.temp.cleanup()

    def test_helper_add_only_copy_and_unchanged_second_call(self):
        first = common.install_helper(self.root, self.package)
        self.assertEqual(first['status'], 'HELPER_INSTALLED_VERIFIED')
        self.assertEqual(len(first['added_files']), 3)
        original = {p: (self.root / p).read_bytes() for p in first['added_files']}
        second = common.install_helper(self.root, self.package)
        self.assertEqual(second['added_files'], [])
        self.assertEqual(set(second['identical_reused_files']), set(first['added_files']))
        self.assertEqual(second['existing_files_replaced'], 0)
        self.assertEqual(original, {p: (self.root / p).read_bytes() for p in original})

    def test_late_manifest_conflict_prevents_all_copies(self):
        target = self.root / 'tools/github_archive_v1/payload/jeet_git_archive/example.py'
        target.parent.mkdir(parents=True)
        target.write_bytes(b'preserve existing user content\n')
        with self.assertRaisesRegex(common.ArchiveError, 'no helper replacement was started'):
            common.install_helper(self.root, self.package)
        self.assertFalse((self.root / 'tools/github_archive_v1/README_KO.md').exists())
        self.assertEqual(target.read_bytes(), b'preserve existing user content\n')

    def test_changed_package_hash_and_escape_are_rejected(self):
        source = self.package / self.records[0]['path']
        source.write_bytes(b'changed package bytes\n')
        with self.assertRaisesRegex(common.ArchiveError, 'identity mismatch'):
            common.install_helper(self.root, self.package)
        self.assertFalse((self.root / 'tools/github_archive_v1').exists())
        for relative in ('../outside', 'C:/outside', '/outside', 'part/../outside', 'part\\..\\outside'):
            with self.subTest(relative=relative), self.assertRaises(common.ArchiveError):
                common.safe_path(self.root, relative)

    def test_writer_conflict_and_exception_release(self):
        path = self.root / '.local/locks/archive.lock'
        with common.writer_lock(path):
            with self.assertRaisesRegex(common.ArchiveError, 'Another Git archive operation'):
                with common.writer_lock(path):
                    self.fail('A second writer must not enter')
        with self.assertRaisesRegex(RuntimeError, 'synthetic interrupted writer'):
            with common.writer_lock(path):
                raise RuntimeError('synthetic interrupted writer')
        with common.writer_lock(path):
            self.assertTrue(path.is_file())

    def test_atomic_replacement_preserves_exact_json_and_no_temporaries(self):
        path = self.root / 'evidence.json'
        common.atomic_json(path, {'value': 1})
        common.atomic_json(path, {'value': 2, 'message': '한글 기록'})
        self.assertEqual(common.read_json(path), {'value': 2, 'message': '한글 기록'})
        self.assertEqual([p.name for p in self.root.iterdir()], ['evidence.json'])


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / 'workspace'
        self.root.mkdir()
        self.package, _ = make_package(self.base / 'package')
        self.report_dir = self.root / '.local/logs/github_archive_v1/fixture_operation'
        self.report_dir.mkdir(parents=True)
        self.repo = {'root': str(self.root), 'branch': 'main', 'head': 'a' * 40,
                     'index_signature': 'fixture-index', 'remote': 'origin'}
        source = {'path': 'eweld/code/example.py', 'bytes': 3, 'sha256': 'b' * 64, 'kind': 'source'}
        archive = {'path': 'eweld/docs/experiment_records/snapshot_fixture/INDEX.json',
                   'bytes': 2, 'sha256': 'c' * 64, 'kind': 'archive'}
        self.before = {'repository': self.repo, 'files': [source], 'deletions': []}
        self.after = {'repository': self.repo, 'files': [source, archive], 'deletions': []}
        self.archive = {'snapshot_relative_path': 'eweld/docs/experiment_records/snapshot_fixture',
                        'stage_paths': [archive['path']], 'status': 'ARCHIVE_READY'}

    def tearDown(self):
        self.temp.cleanup()

    def invoke(self, action, publication=None, *, collector_error=None, before=None, after=None, zip_error=None):
        publication = publication or {'status': 'UPLOAD_VERIFIED', 'local_commit': 'd' * 40,
                                      'remote_commit': 'd' * 40, 'new_commit_created': True}
        tee = cli.Tee(io.StringIO(), self.report_dir / 'CONSOLE.txt')
        try:
            with contextlib.ExitStack() as stack:
                inspect = stack.enter_context(mock.patch.object(cli.publisher, 'inspect_repository', return_value=self.repo))
                install = stack.enter_context(mock.patch.object(cli, 'install_helper', return_value={'status': 'HELPER_INSTALLED_VERIFIED'}))
                plan = stack.enter_context(mock.patch.object(cli.publisher, 'plan_sources', side_effect=[before or self.before, after or self.after]))
                collect = stack.enter_context(mock.patch.object(cli.collector, 'collect', return_value=self.archive, side_effect=collector_error))
                publish = stack.enter_context(mock.patch.object(cli.publisher, 'publish', return_value=publication))
                if zip_error is not None:
                    stack.enter_context(mock.patch.object(cli, '_evidence_zip', side_effect=zip_error))
                stack.enter_context(contextlib.redirect_stdout(tee))
                stack.enter_context(contextlib.redirect_stderr(tee))
                code, report = cli.run_action(self.root, action, 'Synthetic operation fixture', self.package, self.report_dir, tee)
                return code, report, {'inspect': inspect, 'install': install, 'plan': plan,
                                      'collect': collect, 'publish': publish}
        finally:
            tee.close()

    def test_prepare_builds_plan_without_index_commit_or_publish(self):
        code, report, calls = self.invoke('Prepare')
        self.assertEqual(code, 0)
        self.assertEqual(report['status'], 'PREPARED_NOT_UPLOADED')
        self.assertFalse(report['git_index_modified'])
        self.assertFalse(report['git_commit_created'])
        self.assertFalse(report['network_used'])
        calls['install'].assert_called_once()
        calls['publish'].assert_not_called()
        self.assertEqual(calls['collect'].call_args.kwargs['source_files'], cli._source_only(self.before))

    def test_status_uses_local_prior_record_without_install_or_remote_claim(self):
        prior = {'status': 'UPLOAD_VERIFIED', 'local_commit': 'e' * 40}
        common.atomic_json(self.root / '.local/github_archive_v1/LAST_PUBLISH.json', prior)
        code, report, calls = self.invoke('Status')
        self.assertEqual(code, 0)
        self.assertEqual(report['status'], 'LOCAL_STATUS_ONLY')
        self.assertEqual(report['previous_publish_receipt'], prior)
        self.assertFalse(report['remote_rechecked_by_this_command'])
        self.assertFalse(report['source_or_result_install_performed'])
        calls['install'].assert_not_called()
        calls['collect'].assert_not_called()
        calls['publish'].assert_not_called()

    def test_verified_publication_returns0_and_persists_matching_commit(self):
        code, report, calls = self.invoke('Publish')
        self.assertEqual(code, 0)
        self.assertTrue(report['upload_verified'])
        self.assertEqual(report['status'], 'UPLOAD_VERIFIED')
        self.assertEqual(report['publication']['local_commit'], report['publication']['remote_commit'])
        self.assertEqual(report['commit_url'], 'https://github.com/cute0prog/jeet-eweld/commit/' + 'd' * 40)
        receipt = common.read_json(self.root / '.local/github_archive_v1/LAST_PUBLISH.json')
        self.assertEqual(receipt['status'], 'UPLOAD_VERIFIED')
        calls['publish'].assert_called_once()

    def test_push_failed_keeps_local_commit_and_nonzero(self):
        publication = {'status': 'LOCAL_COMMIT_SAVED_PUSH_FAILED', 'local_commit': 'f' * 40,
                       'remote_commit': None, 'new_commit_created': True}
        code, report, _ = self.invoke('Publish', publication)
        self.assertEqual(code, 1)
        self.assertEqual(report['status'], publication['status'])
        self.assertFalse(report['upload_verified'])
        self.assertEqual(report['publication']['local_commit'], 'f' * 40)
        self.assertEqual(common.read_json(self.root / '.local/github_archive_v1/LAST_PUBLISH.json')['local_commit'], 'f' * 40)

    def test_uncertain_remote_readback_returns2_not_false_success(self):
        publication = {'status': 'VERIFICATION_PENDING', 'local_commit': 'f' * 40,
                       'remote_commit': None, 'new_commit_created': False}
        code, report, _ = self.invoke('Publish', publication)
        self.assertEqual(code, 2)
        self.assertFalse(report['upload_verified'])
        self.assertEqual(report['status'], 'VERIFICATION_PENDING')

    def test_source_changes_during_collection_prevent_commit(self):
        after = copy.deepcopy(self.after)
        after['files'][0]['sha256'] = 'f' * 64
        code, report, calls = self.invoke('Publish', after=after)
        self.assertEqual(code, 1)
        self.assertEqual(report['status'], 'FAILED')
        self.assertIn('source changed while collecting', report['error']['message'])
        calls['publish'].assert_not_called()
        self.assertEqual(report['archive'], self.archive)

    def test_collector_failure_preserves_error_and_never_calls_publisher(self):
        code, report, calls = self.invoke('Publish', collector_error=common.ArchiveError('Missing completed result fixture'))
        self.assertEqual(code, 1)
        self.assertEqual(report['error']['message'], 'Missing completed result fixture')
        self.assertTrue(report['existing_results_and_commits_preserved'])
        self.assertTrue((self.report_dir / 'FAILURE.json').is_file())
        calls['publish'].assert_not_called()

    def test_interrupt_is130_with_saved_failure(self):
        code, report, calls = self.invoke('Publish', collector_error=KeyboardInterrupt())
        self.assertEqual(code, 130)
        self.assertEqual(report['status'], 'INTERRUPTED')
        self.assertEqual(report['error']['type'], 'KeyboardInterrupt')
        calls['publish'].assert_not_called()

    def test_operation_zip_full_manifest_excludes_drafts_and_local_index(self):
        common.atomic_json(self.report_dir / 'small.json', {'fixture': True})
        draft = self.report_dir / 'result_snapshot_draft_example/large.json'
        common.atomic_json(draft, {'exclude': 'draft payload'})
        (self.report_dir / 'INDEX_BEFORE_LOCAL_ONLY.bin').write_bytes(b'private local fixture bytes')
        code, report, _ = self.invoke('Prepare')
        self.assertEqual(code, 0)
        zip_path = Path(report['evidence_zip']['zip_path'])
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            self.assertNotIn('result_snapshot_draft_example/large.json', names)
            self.assertNotIn('INDEX_BEFORE_LOCAL_ONLY.bin', names)
            manifest = json.loads(archive.read('MANIFEST.json'))
            self.assertEqual(set(names), {r['path'] for r in manifest['files']} | {'MANIFEST.json'})
            for record in manifest['files']:
                data = archive.read(record['path'])
                self.assertEqual(len(data), record['bytes'])
                self.assertEqual(hashlib.sha256(data).hexdigest(), record['sha256'])
            self.assertEqual(json.loads(archive.read('REPORT.json'))['status'], 'PREPARED_NOT_UPLOADED')
        self.assertEqual(common.sha256(zip_path), report['evidence_zip']['sha256'])

    def test_zip_error_preserves_verified_upload_but_returns1_for_evidence(self):
        code, report, _ = self.invoke('Publish', zip_error=OSError('Synthetic archive write failure'))
        self.assertEqual(code, 1)
        self.assertTrue(report['upload_verified'])
        self.assertEqual(report['status'], 'UPLOAD_VERIFIED')
        self.assertIn('Synthetic archive write failure', report['evidence_zip_error'])

    def test_receipt_write_error_preserves_previously_verified_remote_upload(self):
        original = cli.atomic_json
        def write(path, value):
            if Path(path).name == 'LAST_PUBLISH.json':
                raise OSError('Synthetic local receipt write failure')
            return original(path, value)
        with mock.patch.object(cli, 'atomic_json', side_effect=write):
            code, report, _ = self.invoke('Publish')
        self.assertEqual(code, 1)
        self.assertTrue(report['upload_verified'])
        self.assertEqual(report['status'], 'UPLOAD_VERIFIED_REPORTING_FAILED')
        self.assertTrue(report['reporting_error_after_verified_upload'])
        self.assertEqual(report['publication']['local_commit'], report['publication']['remote_commit'])

    def test_publisher_reporting_error_retains_verified_outcome(self):
        publication = {'status': 'UPLOAD_VERIFIED', 'local_commit': 'd' * 40,
                       'remote_commit': 'd' * 40, 'new_commit_created': True,
                       'reporting_error': 'Synthetic publisher receipt failure'}
        code, report, _ = self.invoke('Publish', publication)
        self.assertEqual(code, 1)
        self.assertTrue(report['upload_verified'])
        self.assertEqual(report['status'], 'UPLOAD_VERIFIED_REPORTING_FAILED')

    def test_main_refuses_another_destination_and_restores_output(self):
        output, errors = io.StringIO(), io.StringIO()
        before = {p.name for p in self.report_dir.parent.iterdir()}
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = cli.main(['--root', str(self.root), '--action', 'Status', '--expected-repository', 'another/repository'])
            self.assertIs(sys.stdout, output)
            self.assertIs(sys.stderr, errors)
        self.assertEqual(code, 1)
        self.assertIn('scoped to cute0prog/jeet-eweld', errors.getvalue())
        self.assertEqual({p.name for p in self.report_dir.parent.iterdir()}, before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
