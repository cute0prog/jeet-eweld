"""Archive integrity fixtures: no model/data dependencies or Git network access."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'payload'))
from jeet_git_archive import collector as c
from jeet_git_archive import publisher


def write(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = c._json_data(data) if isinstance(data, (dict, list)) else data
    path.write_bytes(payload)
    return path


def identity(path, name=None):
    size, sha = c._hash(path)
    return {'path': name or path.name, 'bytes': size, 'sha256': sha}


def fixture_forecast(root, key):
    relative, fingerprint, expected = c.FORECASTS[key]
    evaluation = relative + '/evaluation/'
    files = {}
    for name in ('SUMMARY_64.csv', 'SEED_SUMMARY.csv', 'CLUSTER_SUMMARY.csv', 'CUSTOMER.csv',
                 'CUSTOMER_SEED.csv', 'MONTH_SUMMARY.csv', 'CUSTOMER_MONTH.csv', 'CUSTOMER_MONTH_SEED.csv'):
        files[name] = identity(write(root, evaluation + name, b'fixture,value\nsynthetic,1\n'))
    files['SUPPORT.json'] = identity(write(root, evaluation + 'SUPPORT.json', {'synthetic_fixture': True}))
    metrics = {'schema': 'SYNTHETIC_ARCHIVE_FIXTURE', 'status': 'COMPLETE', 'primary_complete': True,
        'technical_only': False, 'role': 'test', 'expected_seeds': [42, 123, 777],
        'summary_actual_rows': 64, 'summary': [{'synthetic_fixture': True}],
        'calibration_fingerprint': 'synthetic-calibration', 'original_key_digest': 'synthetic-support', 'files': files}
    metrics['evaluation_fingerprint'] = c._fingerprint({k: metrics[k] for k in
        ('summary', 'expected_seeds', 'calibration_fingerprint', 'original_key_digest', 'files')})
    for name in c.REQUIRED_FORECAST_CONTROL:
        write(root, relative + '/' + name, b'fixture,value\nsynthetic,1\n' if name.endswith('.csv') else {'synthetic_fixture': True})
    write(root, relative + '/EXECUTION_CONTRACT.json', {'execution_fingerprint': fingerprint})
    write(root, relative + '/RUN_STATUS.json', {'status': 'COMPLETE', 'calibration_status': 'COMPLETE',
        'evaluation_status': 'COMPLETE', 'train_dev': {'completed_paths': expected, 'expected_paths': expected, 'technical_only': False}})
    write(root, relative + '/EXECUTION_AUDIT.json', {'status': 'PASS', 'execution_fingerprint': fingerprint,
        'evaluation_fingerprint': metrics['evaluation_fingerprint']})
    write(root, evaluation + 'METRICS.json', metrics)
    write(root, relative + '/calibration/CALIBRATION.json', {'synthetic_fixture': True})
    write(root, relative + '/calibration/COEFFICIENTS.csv', b'fixture,value\nsynthetic,1\n')
    # These are intentionally excluded, regardless of extension.
    write(root, relative + '/CONSOLE.txt', b'not for publication\n')
    write(root, relative + '/jobs/model/best.ckpt', b'not a checkpoint fixture')
    write(root, relative + '/predictions/test.npz', b'not an array fixture')
    return relative


def fixture_workspace(root):
    fixture_forecast(root, 'K3')
    fixture_forecast(root, 'K5')
    source = write(root, 'eweld/code/demo.py', b'VALUE = 1\n')
    return [{'path': 'eweld/code/demo.py', **{k: v for k, v in identity(source).items() if k != 'path'}}]


def fixture_nofit(root):
    fingerprint = 'f' * 64
    relative = c.NOFIT_NS + '/runs/size1_' + fingerprint[:24]
    write(root, c.NOFIT_NS + '/LATEST.json', {'run_relative_path': relative, 'analysis_fingerprint': fingerprint})
    write(root, relative + '/ANALYSIS_CONTRACT.json', {'analysis_fingerprint': fingerprint})
    write(root, relative + '/RUN_STATUS.json', {'status': 'COMPLETE', 'analysis_fingerprint': fingerprint,
        'completed_units': 48, 'expected_units': 48, 'audit_relative_path': 'invocations/final/EXECUTION_AUDIT.json',
        'evaluation_relative_path': 'evaluation/final'})
    counts = {'summary': 32, 'seed_summary': 96, 'cluster_summary': 128}
    write(root, relative + '/invocations/final/EXECUTION_AUDIT.json', {'status': 'PASS',
        'analysis_fingerprint': fingerprint, 'completed_units': 48, 'failures': [], 'actual_table_counts': counts})
    evaldir = relative + '/evaluation/final/'
    files = []
    for name in c.NOFIT_TABLES:
        data = b'fixture,value\nsynthetic,1\n'
        if name.endswith('.gz'):
            data = gzip.compress(data, mtime=0)
        files.append(identity(write(root, evaldir + name, data)))
    files.append(identity(write(root, evaldir + 'SUPPORT_AUDIT.json', {'status': 'PASS'})))
    files.append(identity(write(root, evaldir + 'EVALUATION.json', {'status': 'COMPLETE',
        'analysis_fingerprint': fingerprint, 'completed_units': 48, 'summary_status_counts': {'COMPLETE': 32},
        'original_score_reconstruction_status': 'PASS', 'actual_rows': counts})))
    manifest = write(root, evaldir + 'MANIFEST.json', {'files': files})
    write(root, relative + '/EVALUATION_CURRENT.json', {'relative_path': 'evaluation/final',
        'manifest_sha256': c._hash(manifest)[1], 'status': 'COMPLETE'})
    for name in ('SOURCE_MANIFEST.json', 'INPUT_IDENTITIES.json'):
        write(root, relative + '/' + name, {'synthetic_fixture': True})
    write(root, relative + '/COEFFICIENTS128.csv', b'fixture,value\nsynthetic,1\n')
    for part in ('K3', 'K5'):
        for model in c.MODELS:
            for seed in c.SEEDS:
                unit = part + '_' + model + '_seed' + str(seed)
                unitrel = relative + '/units/' + unit
                audit = write(root, unitrel + '/attempts/final/OFFICIAL_RECONSTRUCTION_AUDIT.json', {'status': 'PASS'})
                manifest = write(root, unitrel + '/attempts/final/UNIT_MANIFEST.json', {
                    'status': 'COMPLETE', 'analysis_fingerprint': fingerprint, 'files': [identity(audit)]})
                write(root, unitrel + '/CURRENT.json', {'attempt_relative_path': 'attempts/final',
                    'manifest_sha256': c._hash(manifest)[1], 'status': 'COMPLETE'})
                write(root, unitrel + '/attempts/final/customer_seed.jsonl.gz', gzip.compress(b'{}\n', mtime=0))
    return relative


def fixture_cluster(root):
    relative = 'eweld/results/clustering_compare/fixture_review'
    names = {
        'RESULT.json': {'schema': 'JEET_EWELD_CLUSTER_COMPARE_V1', 'status': 'COMPARISON_COMPLETE_PENDING_MASTER_REVIEW', 'started_utc': '2026-12-04T23:45:33Z'},
        'AUDIT.json': {'status': 'PASS'}, 'COMPARISON_POLICY.json': {'synthetic_fixture': True},
        'tables/primary_summary.csv': b'fixture,value\nsynthetic,1\n',
        'tables/customer_memberships_seed42.csv': b'fixture,value\nsynthetic,1\n',
        'tables/memberships_all_seeds.csv': b'fixture,value\nsynthetic,1\n',
        'MASTER_REVIEW_KO.md': b'Synthetic grouping fixture.\n',
        'REPORT.html': b'<!doctype html><p>Synthetic grouping fixture.</p>\n',
        'figures/primary_cluster_sizes.png': b'synthetic PNG placeholder; no image decoding in archiver',
        'RUN_CONSOLE.txt': b'console excluded\n', 'GIT_CONTEXT.json': {'never_archive': True}}
    bindings = {name: identity(write(root, relative + '/' + name, data), name) for name, data in names.items()}
    write(root, relative + '/EVIDENCE_MANIFEST.json', {'files': bindings})
    return relative


def fixture_smape(root):
    relative = 'eweld/results/nofit_diagnostic_v1/runs/fixture_diagnostic'
    report = write(root, relative + '/snapshots/final/DIAGNOSTIC_METRICS.csv', b'fixture,value\nsynthetic,1\n')
    audit = write(root, relative + '/snapshots/final/DIAGNOSTIC_AUDIT.json', {'status': 'PASS',
        'diagnostic_fingerprint': 'diagnostic-fixture', 'outputs': {'DIAGNOSTIC_METRICS.csv': identity(report)}})
    write(root, relative + '/RUN_STATUS.json', {'schema': 'JEET_EWELD_NOFIT_STATUS_V1', 'status': 'DIAGNOSTIC_COMPLETE',
        'audit': 'PASS', 'diagnostic_fingerprint': 'diagnostic-fixture', 'at': '2026-12-05T13:29:36Z',
        'snapshot_relative_path': 'snapshots/final', 'diagnostic_audit_sha256': c._hash(audit)[1]})
    return relative


def fixture_preparation(root):
    relative = 'eweld/cache/preparation/synthetic/preparation'
    write(root, '.local/CURRENT_PREPARATION.json', {'status': 'PREPARATION_READY',
        'data_and_structure_ready': True, 'preparation_relative_path': relative,
        'preparation_fingerprint': 'prep-fixture', 'partition_fingerprint': 'partition-fixture'})
    prepared = {}
    for name in ('preparation_identity.json', 'preparation_summary.json', 'cohort.csv'):
        payload = b'unique_id\nU1\n' if name.endswith('.csv') else {'synthetic_fixture': True}
        prepared[name] = c._hash(write(root, relative + '/' + name, payload))[1]
    prepared['hourly_test2021/not_present.parquet'] = '0' * 64
    write(root, relative + '/preparation_manifest.json', {'status': 'COMPLETE',
        'preparation_fingerprint': 'prep-fixture', 'artifacts_sha256': prepared})
    parts = {}
    for name in ('membership.csv', 'stability_diagnostics.json'):
        payload = b'unique_id,cluster_label\nU1,0\n' if name.endswith('.csv') else {'synthetic_fixture': True}
        parts[name] = c._hash(write(root, relative + '/partition/' + name, payload))[1]
    write(root, relative + '/partition/partition_summary.json', {'status': 'READY',
        'partition_fingerprint': 'partition-fixture', 'artifacts_sha256': parts})
    return relative


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'repo'
        self.root.mkdir()
        self.work = self.root / '.local/archive_work'
        self.sources = fixture_workspace(self.root)

    def collect(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            result = c.collect(self.root, self.work, source_files=kwargs.get('source_files', self.sources))
        for relative in result['stage_paths']:
            allowed, kind, reason = publisher.path_policy(relative)
            self.assertTrue(allowed, (relative, reason))
            self.assertEqual(kind, 'archive', relative)
        return result

    def test_complete_two_runs_source_pairing_and_idempotence(self):
        originals = {p.relative_to(self.root).as_posix(): c._hash(p) for p in self.root.rglob('*') if p.is_file()}
        first = self.collect()
        snapshot = self.root / first['snapshot_relative_path']
        saved = {p.relative_to(snapshot).as_posix(): p.read_bytes() for p in snapshot.rglob('*') if p.is_file()}
        latest = (self.root / c.ARCHIVE_RELATIVE / 'LATEST.json').read_bytes()
        second = self.collect()
        self.assertTrue(second['reused_existing_snapshot'])
        self.assertEqual(first['content_id'], second['content_id'])
        self.assertEqual(latest, (self.root / c.ARCHIVE_RELATIVE / 'LATEST.json').read_bytes())
        self.assertEqual(saved, {p.relative_to(snapshot).as_posix(): p.read_bytes() for p in snapshot.rglob('*') if p.is_file()})
        self.assertEqual(originals, {name: c._hash(self.root / name) for name in originals})
        self.assertEqual([x['experiment'] for x in first['records']], ['K3', 'K5'])
        self.assertIn('NOFIT_NOT_PRESENT', {x['code'] for x in first['warnings']})
        source_record = json.loads((snapshot / 'SOURCE_FILES.json').read_bytes())
        self.assertEqual(source_record['files'], self.sources)
        self.assertEqual(source_record['status'], 'CURRENT_SOURCE_IDENTITIES_VERIFIED')
        for name in first['stage_paths']:
            self.assertFalse({'results', 'runs', 'jobs', 'predictions', '.local'} & set(Path(name).parts))
            self.assertNotIn('CONSOLE', name)
            self.assertFalse(name.endswith(('.ckpt', '.npz', '.zip')))
        self.assertEqual((self.root / c.ARCHIVE_RELATIVE / '.gitattributes').read_bytes(), b'* -text\n')

    def test_missing_mandatory_full_csv_fails_and_preserves_draft(self):
        relative = c.FORECASTS['K5'][0] + '/evaluation/CUSTOMER_MONTH_SEED.csv'
        (self.root / relative).unlink()
        with self.assertRaisesRegex(c.CollectionError, 'CUSTOMER_MONTH_SEED.csv'):
            self.collect()
        evidence = list(self.work.glob('COLLECTION_FAILURE_*.json'))
        self.assertEqual(len(evidence), 1)
        failure = json.loads(evidence[0].read_bytes())
        self.assertTrue(Path(failure['draft_preserved']).is_dir())
        self.assertFalse(failure['git_commit_or_push_performed'])
        self.assertFalse((self.root / c.ARCHIVE_RELATIVE).exists())

    def test_hash_mismatch_rejected_even_when_recorded_complete(self):
        relative = c.FORECASTS['K3'][0] + '/evaluation/CUSTOMER.csv'
        (self.root / relative).write_bytes(b'different scalar table\n')
        with self.assertRaisesRegex(c.CollectionError, 'hash/size differs'):
            self.collect()

    def test_partial_recorded_run_rejected(self):
        path = self.root / c.FORECASTS['K5'][0] / 'RUN_STATUS.json'
        state = json.loads(path.read_bytes())
        state['status'] = 'PARTIAL'
        path.write_bytes(c._json_data(state))
        with self.assertRaisesRegex(c.CollectionError, 'not COMPLETE'):
            self.collect()

    def test_evaluation_fingerprint_binding_rejected(self):
        path = self.root / c.FORECASTS['K3'][0] / 'evaluation/METRICS.json'
        state = json.loads(path.read_bytes())
        state['summary'] = [{'synthetic_fixture': 'changed'}]
        path.write_bytes(c._json_data(state))
        with self.assertRaisesRegex(c.CollectionError, 'fingerprint'):
            self.collect()

    def test_completed_nofit_all_48_unit_audits_preserved(self):
        relative = fixture_nofit(self.root)
        first = self.collect()
        snapshot = self.root / first['snapshot_relative_path']
        nofit = [r for r in first['records'] if r['experiment'] == 'NOFIT_SIZE1']
        self.assertEqual(nofit[0]['completed_units_recorded'], 48)
        self.assertEqual(len(list((snapshot / 'NOFIT_SIZE1/unit_audits').glob('*/UNIT_MANIFEST.json'))), 48)
        self.assertEqual(len(list((snapshot / 'NOFIT_SIZE1/unit_audits').glob('*/OFFICIAL_RECONSTRUCTION_AUDIT.json'))), 48)
        self.assertTrue((snapshot / 'NOFIT_SIZE1/evaluation/CUSTOMER_MONTH_SEED.csv.gz').is_file())
        self.assertFalse(list(snapshot.rglob('*.jsonl.gz')))
        self.assertTrue((self.root / relative / 'units/K3_dlinear_seed42/attempts/final/customer_seed.jsonl.gz').is_file())

    def test_existing_nofit_namespace_without_latest_is_not_silently_skipped(self):
        (self.root / c.NOFIT_NS).mkdir(parents=True)
        with self.assertRaisesRegex(c.CollectionError, 'LATEST.json'):
            self.collect()

    def test_incomplete_nofit_rejected_before_archive_publication(self):
        relative = fixture_nofit(self.root)
        path = self.root / relative / 'RUN_STATUS.json'
        state = json.loads(path.read_bytes()); state['completed_units'] = 47
        path.write_bytes(c._json_data(state))
        with self.assertRaisesRegex(c.CollectionError, 'all 48 units'):
            self.collect()

    def test_nofit_current_manifest_hash_is_required(self):
        relative = fixture_nofit(self.root)
        path = self.root / relative / 'evaluation/final/MANIFEST.json'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex(c.CollectionError, 'hash/size differs'):
            self.collect()

    @unittest.skipUnless(os.name == 'posix', 'POSIX lock fixture; Windows writer lock uses msvcrt in production.')
    def test_busy_nofit_writer_lock_blocks_archiving(self):
        (self.root / c.NOFIT_NS).mkdir(parents=True)
        with c._nofit_lock(self.root):
            with self.assertRaisesRegex(c.CollectionError, 'being written'):
                with c._nofit_lock(self.root):
                    self.fail('second writer lock unexpectedly acquired')

    def test_gzip_is_lossless_and_deterministic(self):
        relative = 'eweld/results/synthetic/large.csv'
        data = (b'customer,seed,value\nU1,42,0.12345\n' * 2048)
        write(self.root, relative, data)
        selection = c.Selection(self.root)
        selection.add(relative, 'FIXTURE/large.csv')
        paths = []
        with patch.object(c, 'GZIP_THRESHOLD', 100):
            for target in ('draft1', 'draft2'):
                draft = self.work / target; draft.mkdir(parents=True)
                record = c._archive_one(selection, selection.files['FIXTURE/large.csv'], draft)
                name = record['outputs'][0]['path']
                paths.append(draft / name)
                self.assertTrue(record['decoded_original_verified'])
                self.assertEqual(gzip.decompress(paths[-1].read_bytes()), data)
        self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
        self.assertEqual(paths[0].read_bytes()[4:8], b'\0\0\0\0')

    def test_oversized_payload_is_lossless_split_without_dropping_rows(self):
        relative = 'eweld/results/synthetic/incompressible.csv'
        data = bytes(range(256)) * 23
        write(self.root, relative, data)
        selection = c.Selection(self.root)
        selection.add(relative, 'FIXTURE/incompressible.csv')
        draft = self.work / 'split'; draft.mkdir(parents=True)
        with patch.object(c, 'GZIP_THRESHOLD', 20000), patch.object(c, 'MAX_GIT_FILE_BYTES', 2048), patch.object(c, 'SPLIT_RAW_BYTES', 1500):
            record = c._archive_one(selection, selection.files['FIXTURE/incompressible.csv'], draft)
        parts = [p for p in record['outputs'] if p['encoding'] == 'gzip-original-byte-part']
        restored = b''.join(gzip.decompress((draft / row['path']).read_bytes()) for row in parts)
        self.assertEqual(restored, data)
        self.assertEqual(len(parts), 4)
        self.assertTrue(all(p['bytes'] <= 2048 for p in parts))
        descriptor = json.loads((draft / 'FIXTURE/incompressible.csv.parts.json').read_bytes())
        self.assertEqual(descriptor['original_sha256'], hashlib.sha256(data).hexdigest())

    def test_source_plan_stale_or_recursive_rejected(self):
        (self.root / 'eweld/code/demo.py').write_bytes(b'VALUE = 2\n')
        with self.assertRaisesRegex(c.CollectionError, 'Source file changed'):
            self.collect()
        with self.assertRaisesRegex(c.CollectionError, 'recursive'):
            self.collect(source_files=[{'path': c.ARCHIVE_RELATIVE + '/LATEST.json', 'bytes': 0, 'sha256': '0' * 64}])

    def test_source_change_yields_new_snapshot_but_no_git_head_dependency(self):
        first = self.collect()
        write(self.root, '.git/HEAD', b'ref: refs/heads/main\n')
        unchanged = self.collect()
        self.assertEqual(first['content_id'], unchanged['content_id'])
        source = write(self.root, 'eweld/code/demo.py', b'VALUE = 2\n')
        self.sources = [{'path': 'eweld/code/demo.py', 'bytes': source.stat().st_size, 'sha256': c._hash(source)[1]}]
        changed = self.collect()
        self.assertNotEqual(first['content_id'], changed['content_id'])
        self.assertTrue((self.root / first['snapshot_relative_path']).is_dir())

    def test_mutation_during_copy_rejected_before_snapshot_seal(self):
        real = c._archive_one
        changed = [False]
        def wrapped(selection, row, draft):
            result = real(selection, row, draft)
            if not changed[0]:
                changed[0] = True
                (self.root / 'eweld/code/demo.py').write_bytes(b'VALUE = 99\n')
            return result
        with patch.object(c, '_archive_one', wrapped):
            with self.assertRaisesRegex(c.CollectionError, 'Source file changed before snapshot sealing'):
                self.collect()
        self.assertFalse((self.root / c.ARCHIVE_RELATIVE).exists())

    def test_modified_existing_snapshot_never_overwritten(self):
        result = self.collect()
        file = self.root / result['snapshot_relative_path'] / 'K3/evaluation/SUMMARY_64.csv'
        file.write_bytes(b'user edits preserved\n')
        with self.assertRaisesRegex(c.CollectionError, 'missing or changed'):
            self.collect()
        self.assertEqual(file.read_bytes(), b'user edits preserved\n')

    def test_path_traversal_and_symlinks_rejected(self):
        for relative in ('../outside', '/absolute', 'C:/Windows/test', 'eweld/../private', 'eweld//bad'):
            with self.assertRaises(c.CollectionError):
                c._safe(self.root, relative)
        try:
            (self.root / 'link').symlink_to(self.root / 'eweld', target_is_directory=True)
        except (OSError, NotImplementedError):
            return
        with self.assertRaisesRegex(c.CollectionError, 'Symlink/reparse'):
            c._safe(self.root, 'link/code/demo.py')

    def test_optional_cluster_manifest_binds_grouping_tables(self):
        relative = fixture_cluster(self.root)
        result = self.collect()
        snapshot = self.root / result['snapshot_relative_path']
        self.assertTrue((snapshot / 'CLUSTER_COMPARE/tables/memberships_all_seeds.csv').exists())
        self.assertTrue((snapshot / 'CLUSTER_COMPARE/MASTER_REVIEW_KO.md').exists())
        self.assertFalse((snapshot / 'CLUSTER_COMPARE/GIT_CONTEXT.json').exists())
        write(self.root, relative + '/tables/primary_summary.csv', b'corrupt\n')
        with self.assertRaisesRegex(c.CollectionError, 'hash/size differs'):
            self.collect()

    def test_optional_smape_complete_hashes_and_explicit_incomplete_omission(self):
        relative = 'eweld/results/nofit_diagnostic_v1/runs/fixture_diagnostic'
        write(self.root, relative + '/RUN_STATUS.json', {'schema': 'JEET_EWELD_NOFIT_STATUS_V1', 'status': 'PARTIAL'})
        first = self.collect()
        self.assertIn('SMAPE_DIAGNOSTIC', {r['scope'] for r in first['omitted_optional']})
        fixture_smape(self.root)
        second = self.collect()
        snapshot = self.root / second['snapshot_relative_path']
        self.assertTrue((snapshot / 'SMAPE_DIAGNOSTIC/tables/DIAGNOSTIC_METRICS.csv').is_file())

    def test_ready_preparation_metadata_hashes_without_reading_raw_caches(self):
        relative = fixture_preparation(self.root)
        result = self.collect()
        snapshot = self.root / result['snapshot_relative_path']
        self.assertTrue((snapshot / 'PREP_METADATA/partition/membership.csv').is_file())
        self.assertFalse(list(snapshot.rglob('*parquet')))
        write(self.root, relative + '/cohort.csv', b'changed\n')
        with self.assertRaisesRegex(c.CollectionError, 'hash/size differs'):
            self.collect()

    def test_all_curated_scope_stage_paths_pass_publisher_policy(self):
        fixture_nofit(self.root)
        fixture_cluster(self.root)
        fixture_smape(self.root)
        fixture_preparation(self.root)
        result = self.collect()
        self.assertEqual({row['experiment'] for row in result['records']},
            {'K3', 'K5', 'NOFIT_SIZE1', 'SMAPE_DIAGNOSTIC', 'CLUSTER_COMPARE', 'PREPARATION'})
        snapshot = self.root / result['snapshot_relative_path']
        self.assertTrue((snapshot / 'PREP_METADATA/partition/membership.csv').is_file())
        self.assertFalse((snapshot / 'PREPARATION').exists())
        self.assertEqual((snapshot / 'CLUSTER_COMPARE/REPORT.html.txt').read_bytes(),
            (self.root / 'eweld/results/clustering_compare/fixture_review/REPORT.html').read_bytes())
        # Every stage path (including attrs/LATEST, all supplements and every
        # nofit unit audit) is passed through the production publisher policy.
        for relative in result['stage_paths']:
            self.assertEqual(publisher.path_policy(relative), (True, 'archive', ''), relative)


if __name__ == '__main__':
    unittest.main()
