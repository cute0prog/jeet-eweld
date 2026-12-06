"""Full archive/install/Git publication fixtures against local bare repositories.

The only production boundary replaced is the exact remote URL validator. Git
commit, fetch, push and remote readback all execute against disposable repos.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'payload'))
sys.path.insert(0, str(PACKAGE / 'tests'))
from jeet_git_archive import cli, collector, common, publisher
from test_collector import fixture_workspace, fixture_nofit, write
from test_publisher import git


def digest_files(root, directories):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in directories for p in (root / directory).rglob('*') if p.is_file()}


def copy_manifested_package(source, target):
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'PACKAGE_MANIFEST.json'))
    records = []
    for path in sorted(target.rglob('*')):
        if path.is_file():
            content = path.read_bytes()
            records.append({'path': path.relative_to(target).as_posix(), 'bytes': len(content),
                            'sha256': hashlib.sha256(content).hexdigest()})
    manifest = {'schema': 'JEET_GITHUB_ARCHIVE_PACKAGE_MANIFEST_V1', 'files': records,
                'fixture_only': True, 'volatile_build_timestamp_excluded': True}
    (target / 'PACKAGE_MANIFEST.json').write_bytes(
        (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def fixture_preparation(root):
    relative = 'eweld/cache/preparation/synthetic/preparation'
    write(root, '.local/CURRENT_PREPARATION.json', {'status': 'PREPARATION_READY',
        'data_and_structure_ready': True, 'preparation_relative_path': relative,
        'preparation_fingerprint': 'prep-fixture', 'partition_fingerprint': 'partition-fixture'})
    prepared = {}
    for name in ('preparation_identity.json', 'preparation_summary.json', 'cohort.csv'):
        value = b'unique_id\nU1\n' if name.endswith('.csv') else {'synthetic_fixture': True}
        prepared[name] = hashlib.sha256(write(root, relative + '/' + name, value).read_bytes()).hexdigest()
    # No raw cache exists; collection must rely on its identity metadata.
    prepared['hourly_test2021/not_present.parquet'] = '0' * 64
    write(root, relative + '/preparation_manifest.json', {'status': 'COMPLETE',
        'preparation_fingerprint': 'prep-fixture', 'artifacts_sha256': prepared})
    members = write(root, relative + '/partition/membership.csv', b'unique_id,cluster_label\nU1,0\n')
    diagnostics = write(root, relative + '/partition/stability_diagnostics.json', {'synthetic_fixture': True})
    write(root, relative + '/partition/partition_summary.json', {'status': 'READY',
        'partition_fingerprint': 'partition-fixture',
        'artifacts_sha256': {'membership.csv': hashlib.sha256(members.read_bytes()).hexdigest(),
                            'stability_diagnostics.json': hashlib.sha256(diagnostics.read_bytes()).hexdigest()}})


class FullPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root, self.remote = self.base / 'workspace', self.base / 'origin.git'
        self.root.mkdir(); self.remote.mkdir()
        git(self.root, 'init', '-b', 'main')
        git(self.remote, 'init', '--bare', '-b', 'main')
        git(self.root, 'config', 'user.name', 'Archive Fixture Author')
        git(self.root, 'config', 'user.email', 'archive-fixture@example.invalid')
        git(self.root, 'config', 'commit.gpgsign', 'false')
        git(self.root, 'config', 'core.autocrlf', 'false')
        git(self.root, 'remote', 'add', 'origin', str(self.remote))
        write(self.root, '.gitattributes', b'* -text\n')
        write(self.root, 'eweld/.gitattributes', b'* -text\n')
        write(self.root, '.gitignore', b'.local/\neweld/results/\neweld/cache/\neweld/inputs/\n*.gz\n')
        write(self.root, 'README_KO.md', '# Synthetic integration fixture\n'.encode('utf-8'))
        fixture_workspace(self.root)
        fixture_nofit(self.root)
        fixture_preparation(self.root)
        self.originals = digest_files(self.root, ('eweld/results', 'eweld/cache'))
        self.external_package = self.base / 'external_package'
        copy_manifested_package(PACKAGE, self.external_package)
        self.counter = 0
        validator = mock.patch.object(publisher, '_validate_remote_url', return_value=publisher.EXPECTED_REMOTE)
        validator.start(); self.addCleanup(validator.stop)
        # Exercise compressed CSV/JSON records without allocating large fixtures.
        # The same value is held for every invocation, so identity remains stable.
        gzip_policy = mock.patch.object(collector, 'GZIP_THRESHOLD', 1)
        gzip_policy.start(); self.addCleanup(gzip_policy.stop)

    def action(self, action):
        self.counter += 1
        report_dir = self.root / '.local/logs/github_archive_v1' / ('fixture_' + str(self.counter))
        report_dir.mkdir(parents=True)
        output = io.StringIO()
        tee = cli.Tee(output, report_dir / 'CONSOLE.txt')
        try:
            with common.writer_lock(self.root / '.local/locks/github_archive_v1.lock'):
                with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
                    code, report = cli.run_action(self.root, action, 'Archive synthetic evidence',
                                                  self.external_package, report_dir, tee)
        finally:
            tee.close()
        return code, report

    def assert_unchanged_experiments(self):
        current = digest_files(self.root, ('eweld/results', 'eweld/cache'))
        self.assertEqual(self.originals, {name: current.get(name) for name in self.originals})
        # A fresh fixture has no prior writer marker. The collector may create
        # its existing protocol lock; it must not create new result artifacts.
        self.assertLessEqual(set(current) - set(self.originals), {collector.NOFIT_NS + '/.writer.lock'})

    def assert_remote_exact_tree(self, report):
        plan = json.loads((Path(report['report_directory']) / 'UPLOAD_PLAN.json').read_bytes())
        expected = {r['path']: r for r in plan['files']}
        commit = report['publication']['local_commit']
        tree = subprocess.run(['git', '-C', str(self.remote), 'ls-tree', '-rz', '--full-tree', commit],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
        objects = {}
        for entry in tree.split(b'\0'):
            if entry:
                header, path = entry.split(b'\t', 1)
                mode, kind, oid = header.split()
                self.assertEqual(kind, b'blob')
                self.assertIn(mode, (b'100644', b'100755'))
                objects[path.decode('utf-8')] = oid
        self.assertEqual(set(expected), set(objects))
        ordered = sorted(objects)
        result = subprocess.run(['git', '-C', str(self.remote), 'cat-file', '--batch'],
            input=b'\n'.join(objects[name] for name in ordered) + b'\n',
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        stream = io.BytesIO(result.stdout)
        for name in ordered:
            oid, kind, size = stream.readline().strip().split()
            self.assertEqual(oid, objects[name]); self.assertEqual(kind, b'blob')
            data = stream.read(int(size))
            self.assertEqual(stream.read(1), b'\n')
            self.assertEqual(len(data), expected[name]['bytes'], name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected[name]['sha256'], name)
            self.assertEqual(data, (self.root / name).read_bytes(), name)
        self.assertEqual(stream.read(), b'')
        self.assertIn('tools/github_archive_v1/tests/test_integration.py', objects)
        self.assertIn('tools/github_archive_v1/PACKAGE_MANIFEST.json', objects)
        self.assertFalse(any('/results/' in name or '/cache/' in name for name in objects))

    def assert_archive(self, report):
        archive = report['archive']
        snapshot = self.root / archive['snapshot_relative_path']
        collector.verify_snapshot(snapshot, archive['content_id'])
        index = json.loads((snapshot / 'INDEX.json').read_bytes())
        units = [row for row in index['source_to_archive']
                 if row['original_source_relative_path'].endswith('/OFFICIAL_RECONSTRUCTION_AUDIT.json')]
        self.assertEqual(len(units), 48)
        self.assertEqual(len({row['original_source_relative_path'] for row in units}), 48)
        self.assertEqual({r['experiment'] for r in archive['records']}, {'K3', 'K5', 'NOFIT_SIZE1', 'PREPARATION'})
        self.assertTrue(any(row['archive_path'].startswith('PREP_METADATA/') for row in index['source_to_archive']))
        self.assertTrue(any(member['encoding'] == 'gzip-original-bytes'
                            for row in index['source_to_archive'] for member in row['outputs']))
        for row in index['source_to_archive']:
            parts = []
            for member in row['outputs']:
                if member['encoding'] == 'split-reassembly-manifest':
                    continue
                content = (snapshot / member['path']).read_bytes()
                parts.append(gzip.decompress(content) if member['encoding'].startswith('gzip') else content)
            decoded = b''.join(parts)
            self.assertEqual(decoded, (self.root / row['original_source_relative_path']).read_bytes())
        source = json.loads((snapshot / 'SOURCE_FILES.json').read_bytes())
        self.assertFalse(any('/experiment_records/' in r['path'] for r in source['files']))
        return snapshot

    def test_full_package_prepare_publish_repeat_and_source_change(self):
        code, prepared = self.action('Prepare')
        self.assertEqual(code, 0, prepared.get('error'))
        self.assertEqual(prepared['status'], 'PREPARED_NOT_UPLOADED')
        self.assertEqual(git(self.root, 'ls-files'), '')
        self.assertEqual(git(self.remote, 'show-ref', check=False), '')
        self.assert_unchanged_experiments()
        snapshot = self.assert_archive(prepared)
        archive_bytes = {p.relative_to(snapshot).as_posix(): p.read_bytes()
                         for p in snapshot.rglob('*') if p.is_file()}

        code, first = self.action('Publish')
        self.assertEqual(code, 0, first.get('error'))
        self.assertEqual(first['status'], 'UPLOAD_VERIFIED')
        self.assertEqual(first['publication']['local_commit'], git(self.remote, 'rev-parse', 'refs/heads/main'))
        self.assertTrue(first['archive']['reused_existing_snapshot'])
        self.assertEqual(first['archive']['content_id'], prepared['archive']['content_id'])
        self.assert_remote_exact_tree(first)
        self.assert_unchanged_experiments()

        code, second = self.action('Publish')
        self.assertEqual(code, 0, second.get('error'))
        self.assertEqual(second['status'], 'UPLOAD_VERIFIED')
        self.assertEqual(second['archive']['content_id'], first['archive']['content_id'])
        self.assertEqual(second['publication']['local_commit'], first['publication']['local_commit'])
        self.assertFalse(second['publication']['new_commit_created'])
        self.assertEqual(git(self.root, 'rev-list', '--count', 'HEAD'), '1')
        self.assertEqual(archive_bytes, {p.relative_to(snapshot).as_posix(): p.read_bytes()
                                        for p in snapshot.rglob('*') if p.is_file()})

        write(self.root, 'eweld/code/demo.py', b'VALUE = 2\n')
        code, changed = self.action('Publish')
        self.assertEqual(code, 0, changed.get('error'))
        self.assertNotEqual(changed['archive']['content_id'], first['archive']['content_id'])
        self.assertNotEqual(changed['publication']['local_commit'], first['publication']['local_commit'])
        self.assertEqual(git(self.root, 'rev-list', '--count', 'HEAD'), '2')
        self.assert_archive(changed)
        self.assert_remote_exact_tree(changed)
        self.assert_unchanged_experiments()
        self.assertEqual(archive_bytes, {p.relative_to(snapshot).as_posix(): p.read_bytes()
                                        for p in snapshot.rglob('*') if p.is_file()})

    def test_failed_push_reuses_local_commit_and_immutable_archive(self):
        hook = self.remote / 'hooks/pre-receive'
        hook.write_text('#!/bin/sh\nexit 1\n', encoding='utf-8')
        hook.chmod(0o755)
        code, failed = self.action('Publish')
        self.assertEqual(code, 1, failed)
        self.assertEqual(failed['status'], 'LOCAL_COMMIT_SAVED_PUSH_FAILED', failed.get('error'))
        local_commit = git(self.root, 'rev-parse', 'HEAD')
        self.assertEqual(failed['publication']['local_commit'], local_commit)
        self.assertEqual(git(self.remote, 'show-ref', check=False), '')
        self.assert_archive(failed)
        self.assert_unchanged_experiments()
        hook.unlink()

        code, recovered = self.action('Publish')
        self.assertEqual(code, 0, recovered.get('error'))
        self.assertEqual(recovered['status'], 'UPLOAD_VERIFIED')
        self.assertEqual(recovered['publication']['local_commit'], local_commit)
        self.assertEqual(recovered['publication']['remote_commit'], local_commit)
        self.assertEqual(recovered['archive']['content_id'], failed['archive']['content_id'])
        self.assertTrue(recovered['archive']['reused_existing_snapshot'])
        self.assertFalse(recovered['publication']['new_commit_created'])
        self.assertEqual(git(self.root, 'rev-list', '--count', 'HEAD'), '1')
        self.assert_remote_exact_tree(recovered)
        self.assert_unchanged_experiments()


if __name__ == '__main__':
    unittest.main(verbosity=2)
