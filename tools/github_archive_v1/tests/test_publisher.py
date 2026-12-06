"""Native Git fixtures use isolated local bare repositories; no GitHub writes."""
from __future__ import annotations

import contextlib
import gzip
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'payload'))
from jeet_git_archive import publisher as p


def git(root, *args, check=True):
    result = subprocess.run(['git', '-C', str(root), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if check and result.returncode:
        raise AssertionError(result.stderr.decode('utf-8', 'replace'))
    return result.stdout.decode('utf-8', 'replace').strip()


class GitFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / 'workspace'
        self.remote = self.base / 'origin.git'
        self.root.mkdir()
        self.remote.mkdir()
        git(self.root, 'init', '-b', 'main')
        git(self.remote, 'init', '--bare', '-b', 'main')
        git(self.root, 'config', 'user.name', 'Fixture Author')
        git(self.root, 'config', 'user.email', 'fixture@example.invalid')
        git(self.root, 'config', 'commit.gpgsign', 'false')
        git(self.root, 'config', 'core.autocrlf', 'false')
        git(self.root, 'remote', 'add', 'origin', str(self.remote))
        self.put('.gitignore', '.local/\neweld/results/\neweld/inputs/\n*.gz\n')
        self.put('.gitattributes', '* -text\n')
        self.put('eweld/.gitattributes', '* -text\n')
        self.put('eweld/SOURCE_PROVENANCE.json', '{}\n')
        self.put('README_KO.md', '# Fixture\n')
        self.put('eweld/code/core.py', 'value = 1\n')
        self.evidence = self.root / '.local/evidence'
        self.validator = mock.patch.object(p, '_validate_remote_url', return_value=p.EXPECTED_REMOTE)
        self.validator.start()

    def tearDown(self):
        self.validator.stop()
        self.temp.cleanup()

    def put(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode() if isinstance(content, str) else content)
        return path

    def run_publish(self, plan=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return p.publish(self.root, plan or p.plan_sources(self.root), evidence_dir=self.evidence)

    def test_first_save_exact_bytes_and_second_run_no_new_commit(self):
        self.put('eweld/docs/experiment_records/.gitattributes', '* -text\n')
        path = 'eweld/docs/experiment_records/snapshot_12345/metrics.csv.gz'
        self.put(path, gzip.compress(b'model,mae\ndlinear,1.5\n', mtime=0))
        first = self.run_publish()
        self.assertEqual(first['status'], 'UPLOAD_VERIFIED')
        self.assertEqual(first['local_commit'], git(self.remote, 'rev-parse', 'refs/heads/main'))
        self.assertTrue(first['new_commit_created'])
        self.assertEqual(git(self.root, 'rev-list', '--count', 'HEAD'), '1')
        second = self.run_publish()
        self.assertEqual(second['status'], 'UPLOAD_VERIFIED')
        self.assertFalse(second['new_commit_created'])
        self.assertEqual(first['local_commit'], second['local_commit'])
        self.assertEqual(git(self.root, 'rev-list', '--count', 'HEAD'), '1')
        self.assertIn(path, git(self.root, 'ls-tree', '-r', '--name-only', 'HEAD'))

    def test_modified_added_deleted_sources_are_published(self):
        self.run_publish()
        self.put('eweld/code/core.py', 'value = 2\n')
        self.put('eweld/scripts/NEW.ps1', 'Write-Host "fixture"\n')
        (self.root / 'README_KO.md').unlink()
        plan = p.plan_sources(self.root)
        self.assertEqual(plan['deletions'], ['README_KO.md'])
        result = self.run_publish(plan)
        self.assertEqual(result['status'], 'UPLOAD_VERIFIED')
        self.assertEqual(git(self.remote, 'show', 'main:eweld/code/core.py'), 'value = 2')
        self.assertNotIn('README_KO.md', git(self.root, 'ls-tree', '-r', '--name-only', 'HEAD'))

    def test_unknown_pre_staged_file_is_rejected_without_index_change(self):
        self.put('personal_notes.txt', 'Unrelated staged file\n')
        git(self.root, 'add', '--', 'personal_notes.txt')
        before = (self.root / '.git/index').read_bytes()
        with self.assertRaisesRegex(p.PublisherError, 'outside the source'):
            p.plan_sources(self.root)
        self.assertEqual(before, (self.root / '.git/index').read_bytes())

    def test_raw_pre_staged_file_is_rejected_preserving_index(self):
        self.put('eweld/inputs/U1.csv', 'private raw fixture\n')
        git(self.root, 'add', '-f', '--', 'eweld/inputs/U1.csv')
        before = (self.root / '.git/index').read_bytes()
        with self.assertRaisesRegex(p.PublisherError, 'outside the source'):
            p.plan_sources(self.root)
        self.assertEqual(before, (self.root / '.git/index').read_bytes())

    def test_source_change_after_plan_stops_before_staging(self):
        plan = p.plan_sources(self.root)
        self.put('eweld/code/core.py', 'value = 5\n')
        before = p._logical_index(self.root)
        with self.assertRaisesRegex(p.PublisherError, 'changed'):
            self.run_publish(plan)
        self.assertEqual(before, p._logical_index(self.root))
        self.assertEqual(git(self.remote, 'show-ref', check=False), '')

    def test_index_change_after_plan_is_preserved_and_rejected(self):
        plan = p.plan_sources(self.root)
        git(self.root, 'add', '--', 'README_KO.md')
        before = p._logical_index(self.root)
        with self.assertRaisesRegex(p.PublisherError, 'index_signature changed'):
            self.run_publish(plan)
        self.assertEqual(before, p._logical_index(self.root))

    def test_git_text_conversion_rejected_before_commit(self):
        self.put('eweld/.gitattributes', '*.py text eol=lf\n')
        self.put('eweld/code/core.py', b'value = 1\r\n')
        with self.assertRaisesRegex(p.PublisherError, 'line-ending conversion'):
            self.run_publish()
        self.assertEqual(git(self.root, 'rev-parse', '--verify', 'HEAD', check=False), '')
        self.assertEqual(git(self.remote, 'show-ref', check=False), '')

    def test_remote_ahead_stops_before_staging_without_history_changes(self):
        self.run_publish()
        peer = self.base / 'peer'
        git(self.base, 'clone', str(self.remote), str(peer))
        git(peer, 'config', 'user.name', 'Other Fixture')
        git(peer, 'config', 'user.email', 'other@example.invalid')
        git(peer, 'config', 'commit.gpgsign', 'false')
        (peer / 'README_KO.md').write_text('remote update\n')
        git(peer, 'add', 'README_KO.md')
        git(peer, 'commit', '-m', 'Remote update')
        git(peer, 'push', 'origin', 'main')
        self.put('eweld/code/core.py', 'value = 3\n')
        plan = p.plan_sources(self.root)
        before = p._logical_index(self.root)
        head = git(self.root, 'rev-parse', 'HEAD')
        with self.assertRaisesRegex(p.PublisherError, 'REMOTE_RECONCILIATION_REQUIRED'):
            self.run_publish(plan)
        self.assertEqual(before, p._logical_index(self.root))
        self.assertEqual(head, git(self.root, 'rev-parse', 'HEAD'))

    def test_removed_raw_file_in_outgoing_history_is_rejected(self):
        git(self.root, 'add', '.')
        git(self.root, 'commit', '-m', 'Source baseline')
        self.put('eweld/inputs/U1.csv', 'raw historical fixture\n')
        git(self.root, 'add', '-f', 'eweld/inputs/U1.csv')
        git(self.root, 'commit', '-m', 'Bad historical raw fixture')
        git(self.root, 'rm', 'eweld/inputs/U1.csv')
        git(self.root, 'commit', '-m', 'Remove fixture raw')
        before = git(self.root, 'rev-parse', 'HEAD')
        with self.assertRaisesRegex(p.PublisherError, 'outgoing historical commit'):
            self.run_publish()
        self.assertEqual(before, git(self.root, 'rev-parse', 'HEAD'))
        self.assertEqual(git(self.remote, 'show-ref', check=False), '')

    def test_push_failure_preserves_local_commit(self):
        hook = self.remote / 'hooks/pre-receive'
        hook.write_text('#!/bin/sh\nexit 1\n')
        hook.chmod(0o755)
        result = self.run_publish()
        self.assertEqual(result['status'], 'LOCAL_COMMIT_SAVED_PUSH_FAILED')
        self.assertTrue(result['local_commit'])
        self.assertEqual(result['local_commit'], git(self.root, 'rev-parse', 'HEAD'))
        self.assertEqual(git(self.remote, 'show-ref', check=False), '')

    def test_successful_push_failed_readback_is_verification_pending(self):
        with mock.patch.object(p, '_remote_head', side_effect=[None, p.PublisherError('synthetic readback outage')]):
            result = self.run_publish()
        self.assertEqual(result['status'], 'VERIFICATION_PENDING')
        self.assertEqual(result['push_exit_code'], 0)
        self.assertEqual(result['local_commit'], git(self.remote, 'rev-parse', 'refs/heads/main'))

    def test_final_receipt_failure_preserves_verified_upload_facts(self):
        original_write = p._write

        def fail_final_receipt(path, value):
            if Path(path).name == 'PUBLISH_RECEIPT.json' and value.get('status') == 'UPLOAD_VERIFIED':
                raise PermissionError('synthetic receipt lock')
            return original_write(path, value)

        with mock.patch.object(p, '_write', side_effect=fail_final_receipt):
            result = self.run_publish()
        self.assertEqual(result['status'], 'UPLOAD_VERIFIED')
        self.assertIn('synthetic receipt lock', result['reporting_error'])
        self.assertEqual(result['local_commit'], git(self.remote, 'rev-parse', 'refs/heads/main'))

    def test_secret_and_large_new_file_are_not_uploaded(self):
        token = 'gh' + 'p_' + 'x' * 36
        self.put('eweld/code/core.py', 'value = "' + token + '"\n')
        with self.assertRaisesRegex(p.PublisherError, 'Possible github_token') as caught:
            p.plan_sources(self.root)
        self.assertNotIn(token, str(caught.exception))
        self.put('eweld/code/core.py', 'x' * 100)
        with mock.patch.object(p, 'MAX_NEW_FILE_BYTES', 64), self.assertRaisesRegex(p.PublisherError, '45 MiB'):
            p.plan_sources(self.root)

    def test_gzip_json_and_chunk_archive_supported_even_when_ignored(self):
        for name in ('audit.json.gz', 'large.csv.part0001.gz'):
            self.put('eweld/docs/experiment_records/snapshot_x/' + name, gzip.compress(b'{"fixture":true}\n', mtime=0))
        plan = p.plan_sources(self.root)
        self.assertEqual(len([r for r in plan['files'] if r['kind'] == 'archive']), 2)
        self.assertEqual(self.run_publish(plan)['status'], 'UPLOAD_VERIFIED')

    def test_ignored_source_is_reported_without_force_adding(self):
        self.put('.gitignore', '.local/\n*.py\n')
        with self.assertRaisesRegex(p.PublisherError, 'Source-looking files are excluded'):
            p.plan_sources(self.root)
        self.assertEqual(git(self.root, 'ls-files'), '')

    def test_package_sources_have_no_self_blocking_secret_or_type(self):
        destination = self.root / 'tools/github_archive_v1'
        shutil.copytree(PACKAGE, destination, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        plan = p.plan_sources(self.root)
        selected = {r['path'] for r in plan['files']}
        self.assertIn('tools/github_archive_v1/payload/jeet_git_archive/publisher.py', selected)
        self.assertIn('tools/github_archive_v1/tests/test_publisher.py', selected)
        self.assertFalse(any(r['kind'] == 'archive' for r in plan['files']))


class PolicyTests(unittest.TestCase):
    def test_exact_remote_only_no_credentials_logged(self):
        for url in (p.EXPECTED_REMOTE, 'git@github.com:cute0prog/jeet-eweld.git', 'ssh://git@github.com/cute0prog/jeet-eweld'):
            self.assertEqual(p._validate_remote_url(url), p.EXPECTED_REMOTE)
        for url in ('https://github.com/cute0prog/jeet', 'https://' + 'user:password@' + 'github.com/cute0prog/jeet-eweld.git',
                    'https://github.com/other/jeet-eweld.git'):
            with self.assertRaises(p.PublisherError) as caught:
                p._validate_remote_url(url)
            self.assertNotIn(url, str(caught.exception))

    def test_path_allowlist_separates_source_and_curated_evidence(self):
        for path in ('eweld/.gitattributes', 'eweld/SOURCE_PROVENANCE.json', '.gitattributes',
                     'tools/JEET.ps1', 'eweld/configs/nofit_size_factor_v1/authority/source_records/K3/EXECUTION_CONTRACT.json'):
            self.assertTrue(p.path_policy(path)[0], path)
        for path in ('eweld/inputs/U1.csv', 'eweld/results/a.json', 'eweld/.venv_paper310/a.py',
                     'eweld/code/weights.ckpt', 'eweld/code/private.pem', '.env', 'eweld/code/archive.zip'):
            self.assertFalse(p.path_policy(path)[0], path)
        with self.assertRaises(p.PublisherError):
            p.path_policy('../unsafe.py')


if __name__ == '__main__':
    unittest.main(verbosity=2)
