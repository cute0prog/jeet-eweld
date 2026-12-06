"""Synthetic source-binding fixtures. No original arrays, model imports or GPU."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / 'code/jeet_diagnostic_v1/reader.py'
spec = importlib.util.spec_from_file_location('jeet_nofit_fixture_reader', MODULE)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def identity(path):
    b = path.read_bytes()
    return {'sha256': hashlib.sha256(b).hexdigest(), 'bytes': len(b)}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.run = self.root / 'eweld/results/fixture'
        self.prep = self.root / 'eweld/cache/fixture'
        self.run.mkdir(parents=True)
        self.prep.mkdir(parents=True)
        self.ids = ['U1', 'U2', 'U3']
        self.t = r.timestamp_ns('2021-01-01')
        self.index = (self.t - r.timestamp_ns('2018-01-01')) // r.HOUR_NS
        self.origins = np.array([self.t], dtype=np.int64)
        self.y = np.full((1, 24), 3., dtype=np.float64)
        self.prep_id = {'preparation_fingerprint': 'prep', 'cohort_fingerprint': 'cohort',
                        'partition_fingerprint': 'partition', 'portable_preparation_fingerprint': 'portable'}
        self.clusters = dict(zip(self.ids, range(3)))
        self.pins = {'source_run_relative_path': 'eweld/results/fixture', 'execution_fingerprint': 'execution',
                     'models': ['dlinear'], 'seeds': [42], 'ordered_ids': self.ids,
                     'test_customer_ids': self.ids, 'fixed_membership': self.clusters,
                     'preparation_relative_path': 'eweld/cache/fixture', 'preparation_identity': self.prep_id,
                     'controls': {}}
        self.contract = {'execution_fingerprint': 'execution', 'status': 'FROZEN_BEFORE_TEST',
                         'run_relative_path': self.pins['source_run_relative_path'],
                         'settings': {'models': {'dlinear': {}}, 'seeds': [42], 'history': 504, 'horizon': 24,
                                      'splits': {'train': ['2018-01-01', '2020-01-01'], 'test': ['2021-01-01', '2022-01-01']},
                                      'prediction_clipping': None, 'unit': 'kWh'},
                         'ordered_ids': self.ids, 'fixed_membership': self.clusters, 'preparation_identity': self.prep_id}
        self.support = {'actual_customer_ids': self.ids,
                        'actual': {'ids': self.ids, 'window_counts_per_customer': {u: 1 for u in self.ids},
                                   'windows': 3, 'keys_digest': r.fingerprint([(u, self.t, 24) for u in self.ids]),
                                   'value_mask_window_digest': 'accepted-full-input-digest'}}
        self.audit = {'cohort_ids': self.ids, 'test_value_access_allowed': True,
                      'input_identities': self.prep_id, 'preparation_relative_path': 'eweld/cache/fixture',
                      'consumed_files_verified': {}}
        protocol = {'history_hours': 504, 'horizon_hours': 24, 'origin_step_hours': 24, 'cutoff_hour': 0,
                    'minimum_history_presence_fraction': .95, 'primary_window_policy': 'masked_no_imputation',
                    'mask_meaning': 'published_released_value_exists_not_original_observation'}
        write_json(self.prep / 'preparation_summary.json', {'data_protocol': protocol})
        with (self.prep / 'windows_test.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['unique_id', 'origin', 'origin_index', 'split', 'primary_eligible'])
            w.writeheader()
            for uid in self.ids:
                w.writerow({'unique_id': uid, 'origin': '2021-01-01', 'origin_index': self.index,
                            'split': 'test', 'primary_eligible': 1})
        for uid in self.ids:
            for directory, start, end, value in [('hourly_pretest', '2018-01-01', '2021-01-01', 1.),
                                                ('hourly_test2021', '2021-01-01', '2022-01-01', 3.)]:
                length = (r.timestamp_ns(end) - r.timestamp_ns(start)) // r.HOUR_NS
                path = self.prep / directory / (uid + '.npz')
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, unique_id=np.asarray(uid), grid_start=np.asarray(start),
                                    grid_end_exclusive=np.asarray(end), preparation_fingerprint=np.asarray('prep'),
                                    y=np.full(length, value), released_mask=np.ones(length, dtype=np.uint8))
        for path in self.prep.rglob('*'):
            if path.is_file():
                self.audit['consumed_files_verified'][path.relative_to(self.prep).as_posix()] = identity(path)
        jobs = []
        for kind in r.KINDS:
            clusters = [None] if kind == 'global' else range(3)
            for cluster in clusters:
                job_id = f'dlinear_seed42_{kind}_' + ('all' if kind == 'global' else f'c{cluster}')
                job_fp = r.fingerprint(job_id)
                best_sha = r.fingerprint('best-' + job_id)
                ids = self.ids if kind == 'global' else [u for u in self.ids if self.clusters[u] == cluster]
                bank = {'schema': 'JEET_EWELD8_PREDICTION_BANK_V1', 'status': 'COMPLETE', 'role': 'test',
                        'job_fingerprint': job_fp, 'best_state_sha256': best_sha, 'unit': 'kWh',
                        'forecast_clipping': False, 'technical_only': False, 'target_values_used_in_forward': False,
                        'role_customer_support_preserved': True, 'ordered_ids': ids, 'customers': len(ids),
                        'origins': len(ids), 'files': {}, 'key_digest': self.support['actual']['keys_digest'],
                        'input_digest': self.support['actual']['value_mask_window_digest']}
                parent = self.run / 'jobs' / job_id / 'predictions/test'
                parent.mkdir(parents=True)
                for uid in ids:
                    path = parent / (uid + '.npz')
                    np.savez_compressed(path, origins_ns=self.origins, y=self.y, prediction=self.y + 1,
                                        customer_id=np.asarray(uid), role=np.asarray('test'), unit=np.asarray('kWh'),
                                        job_fingerprint=np.asarray(job_fp))
                    bank['files'][uid] = {'relative_path': uid + '.npz', **identity(path), 'origins': 1,
                                          'key_target_digest': r.array_hash(self.origins.astype('<i8'), self.y.astype('<f8')),
                                          'key_digest': r.fingerprint({'uid': uid, 'origins_ns': [self.t], 'horizon': 24, 'unit': 'kWh'})}
                write_json(parent / 'PREDICTION_BANK.json', bank)
                jobs.append({'job_id': job_id, 'fingerprint': job_fp, 'best_state_sha256': best_sha,
                             'status': 'COMPLETE', 'technical_only': False})
        for relative, value in [('EXECUTION_CONTRACT.json', self.contract), ('TEST_SUPPORT.json', self.support),
                                ('DATA_ACCESS_AUDIT_TEST.json', self.audit), ('JOB_REGISTER.json', {'rows': jobs}),
                                ('calibration/CALIBRATION.json', {'cells': []})]:
            write_json(self.run / relative, value)
        self.repin()

    def repin(self):
        self.pins['controls'] = {p.relative_to(self.run).as_posix(): identity(p) for p in self.run.rglob('*.json')}

    def reader(self):
        return r.SourceReader(self.root, self.run, self.pins)

    def mutate_prediction(self, **arrays):
        parent = self.run / 'jobs/dlinear_seed42_global_all/predictions/test'
        path = parent / 'U1.npz'
        with np.load(path, allow_pickle=False) as data:
            values = {k: data[k].copy() for k in data.files}
        values.update(arrays)
        np.savez_compressed(path, **values)
        bank = json.loads((parent / 'PREDICTION_BANK.json').read_text())
        bank['files']['U1'].update(identity(path))
        write_json(parent / 'PREDICTION_BANK.json', bank)
        self.repin()

    def mutate_hourly(self, directory, **arrays):
        path = self.prep / directory / 'U1.npz'
        with np.load(path, allow_pickle=False) as data:
            values = {k: data[k].copy() for k in data.files}
        values.update(arrays)
        np.savez_compressed(path, **values)
        relative = path.relative_to(self.prep).as_posix()
        self.audit['consumed_files_verified'][relative] = identity(path)
        write_json(self.run / 'DATA_ACCESS_AUDIT_TEST.json', self.audit)
        self.repin()


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.f = Fixture(self.temp.name)

    def test_bounded_valid_read_reconstructs_fixed_keys_targets_and_donors(self):
        reader = self.f.reader()
        self.assertEqual(reader.inspect()['status'], 'PASS')
        customer = reader.customer('U1')
        self.assertEqual(len(customer['train_y']), 17520)
        self.assertTrue(np.array_equal(customer['y'], self.f.y))
        self.assertTrue(np.all(customer['naive24'] == 1))
        self.assertTrue(np.all(customer['naive168'] == 1))
        # Independently mirror the accepted statistics.canonical_block bytes;
        # prediction-bank array_hash uses dtype/shape framing and is different.
        canonical = hashlib.sha256(
            b'JEET_EWELD_EXACT_TARGET_KEYS_V1\0U1\0' +
            self.f.origins.astype('<i8').tobytes() + self.f.y.astype('<f8').tobytes() +
            b'horizon=24;target=origin+(h-1)hour;all_target_mask=1').hexdigest()
        self.assertEqual(customer['key_target_digest'], canonical)
        self.assertEqual(customer['bank_key_target_digest'],
                         r.array_hash(self.f.origins.astype('<i8'), self.f.y.astype('<f8')))
        self.assertNotEqual(customer['key_target_digest'], customer['bank_key_target_digest'])
        self.assertTrue(np.all(reader.predictions('dlinear', 42, 'global', 'U1', customer) == 4))
        self.assertTrue(all(not Path(x['relative_path']).is_absolute() for x in customer['input_files']))

    def test_missing_arrays_reported_without_silent_support_reduction(self):
        path = self.f.run / 'jobs/dlinear_seed42_global_all/predictions/test/U1.npz'
        path.unlink()
        result = self.f.reader().inspect()
        self.assertEqual(result['status'], 'INPUTS_MISSING')
        self.assertEqual(result['missing_input_count'], 1)
        self.assertEqual(result['test_customers'], 3)
        self.assertFalse(result['prediction_arrays_opened'])

    def test_control_hash_corruption_rejected(self):
        path = self.f.run / 'TEST_SUPPORT.json'
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(r.SourceReadError, 'SHA256 mismatch'):
            self.f.reader().inspect()

    def test_shared_windows_validation_cannot_be_skipped_by_customer_resume(self):
        reader = self.f.reader(); reader.inspect()
        path = self.f.prep / 'windows_test.csv'
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(r.SourceReadError, 'SHA256 mismatch'):
            reader.validate_shared_inputs()

    def test_shared_inputs_recorded_on_each_customer_and_revalidated(self):
        reader = self.f.reader(); reader.inspect()
        shared = reader.validate_shared_inputs()
        self.assertEqual(len(shared), 2)
        customer = reader.customer('U1')
        recorded = {record['relative_path'] for record in customer['input_files']}
        self.assertTrue({record['relative_path'] for record in shared}.issubset(recorded))
        path = self.f.prep / 'windows_test.csv'
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(r.SourceReadError, 'SHA256 mismatch'):
            reader.validate_shared_inputs()

    def test_prediction_hash_corruption_rejected(self):
        reader = self.f.reader(); reader.inspect(); customer = reader.customer('U1')
        path = self.f.run / 'jobs/dlinear_seed42_global_all/predictions/test/U1.npz'
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(r.SourceReadError, 'SHA256 mismatch'):
            reader.predictions('dlinear', 42, 'global', 'U1', customer)

    def test_metric_identity_cannot_substitute_for_prediction_bank_identity(self):
        reader = self.f.reader(); reader.inspect(); customer = reader.customer('U1')
        customer['bank_key_target_digest'] = customer['key_target_digest']
        with self.assertRaisesRegex(r.SourceReadError, 'Prediction-bank exact target/key digest mismatch'):
            reader.predictions('dlinear', 42, 'global', 'U1', customer)

    def test_prediction_exact_keys_not_only_length_checked(self):
        self.f.mutate_prediction(origins_ns=self.f.origins + 1)
        reader = self.f.reader(); reader.inspect(); customer = reader.customer('U1')
        with self.assertRaisesRegex(r.SourceReadError, 'exact origin keys mismatch'):
            reader.predictions('dlinear', 42, 'global', 'U1', customer)

    def test_prediction_exact_targets_not_only_shape_checked(self):
        changed = self.f.y.copy(); changed[0, 0] += 1
        self.f.mutate_prediction(y=changed)
        reader = self.f.reader(); reader.inspect(); customer = reader.customer('U1')
        with self.assertRaisesRegex(r.SourceReadError, 'exact target values mismatch'):
            reader.predictions('dlinear', 42, 'global', 'U1', customer)

    def test_prediction_nonfinite_and_wrong_shape_rejected(self):
        for array, message in [(np.full((1, 24), np.nan), 'Non-finite prediction'),
                               (np.ones((1, 23)), 'shape mismatch')]:
            with self.subTest(message=message):
                self.f.mutate_prediction(prediction=array)
                reader = self.f.reader(); reader.inspect(); customer = reader.customer('U1')
                with self.assertRaisesRegex(r.SourceReadError, message):
                    reader.predictions('dlinear', 42, 'global', 'U1', customer)

    def test_unreleased_target_rejected_even_when_neutral_storage_and_hashes_valid(self):
        y = np.full(8760, 3.); mask = np.ones(8760, dtype=np.uint8)
        y[0] = 0.; mask[0] = 0
        self.f.mutate_hourly('hourly_test2021', y=y, released_mask=mask)
        reader = self.f.reader(); reader.inspect()
        with self.assertRaisesRegex(r.SourceReadError, 'released mask contract'):
            reader.customer('U1')

    def test_hourly_hash_corruption_rejected(self):
        path = self.f.prep / 'hourly_pretest/U1.npz'
        path.write_bytes(path.read_bytes() + b'changed')
        reader = self.f.reader(); reader.inspect()
        with self.assertRaisesRegex(r.SourceReadError, 'SHA256 mismatch'):
            reader.customer('U1')

    def test_unreleased_nonzero_storage_and_wrong_hourly_shape_rejected(self):
        y = np.ones(26304); mask = np.ones(26304, dtype=np.uint8); mask[0] = 0
        self.f.mutate_hourly('hourly_pretest', y=y, released_mask=mask)
        reader = self.f.reader(); reader.inspect()
        with self.assertRaisesRegex(r.SourceReadError, 'neutral zero'):
            reader.customer('U1')
        self.f.mutate_hourly('hourly_pretest', y=np.ones((2, 13152)), released_mask=np.ones((2, 13152)))
        reader = self.f.reader(); reader.inspect()
        with self.assertRaisesRegex(r.SourceReadError, 'shape mismatch'):
            reader.customer('U1')

    def test_missing_naive_donor_does_not_remove_neural_support(self):
        y = np.ones(26304); mask = np.ones(26304, dtype=np.uint8)
        y[-24] = 0; mask[-24] = 0
        self.f.mutate_hourly('hourly_pretest', y=y, released_mask=mask)
        reader = self.f.reader(); reader.inspect()
        with self.assertRaisesRegex(r.SourceReadError, 'support cannot be reduced'):
            reader.customer('U1')

    def test_path_traversal_cannot_redirect_accepted_input(self):
        pins = dict(self.f.pins)
        pins['source_run_relative_path'] = '../outside'
        with self.assertRaisesRegex(r.SourceReadError, 'leaves its accepted root'):
            r.SourceReader(self.f.root, self.f.run, pins)


if __name__ == '__main__':
    unittest.main(verbosity=2)
