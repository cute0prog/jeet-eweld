"""Small-fixture tests of K5 evaluation/support/cost risks; no model dependencies."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from jeet_forecast_k5_v1.common import dump_json, file_identity, load_json, write_npz
from jeet_forecast_k5_v1.data import array_hash
from jeet_forecast_k5_v1 import evaluation, comparison_k3 as comparison, diagnostic_k5 as diagnostic
from jeet_forecast_k5_v1 import statistics as stats, audit, reporting


CLUSTERS = dict(zip(['U' + str(i + 1) for i in range(156)],
                    [c for c, n in enumerate((41, 41, 36, 18, 20)) for _ in range(n)]))
ELIGIBLE = {u: c for u, c in CLUSTERS.items() if u not in ('U41', 'U118', 'U136')}
ORIGIN = np.array([1609459200000000000], dtype=np.int64)


def canonical_row(model, method, uid, cluster, seed, value=1.0):
    y = np.ones((1, 24), dtype=np.float64)
    return {'model': model, 'method': method, 'customer': uid, 'cluster': cluster,
            'seed': seed, 'period': 'ALL', 'status': 'COMPLETE', 'technical_only': False,
            'key_target_digest': stats.canonical_block(uid, ORIGIN, y)[2],
            'origin_count': 1, 'target_count': 24, 'mae': value, 'rmse': value,
            'smape': value, 'structural_fallback': False}


class EvaluationMathTests(unittest.TestCase):
    def test_k5_c3_c4_coordinates_and_scope(self):
        self.assertEqual(evaluation._coordinates('tsmixer_seed777_l2sp_c4'), ('tsmixer', 777, 'l2sp', 4))
        self.assertEqual(evaluation._coordinates('tide_seed123_scratch_c3')[-1], 3)
        with self.assertRaises(Exception):
            evaluation._coordinates('tide_seed123_scratch_c5')
        prepared = type('Prepared', (), {'ids': list(CLUSTERS), 'clusters': CLUSTERS})()
        self.assertEqual(len(evaluation._selection_scope(prepared, None, False)), 156)
        with self.assertRaises(Exception):
            evaluation._selection_scope(prepared, (0, 1, 2), False)

    def test_full80_calibration_uses_train_n18_not_test17(self):
        accumulator = stats.CalibrationAccumulator(CLUSTERS)
        y = np.ones((1, 24), dtype=np.float64)
        sizes = {}
        for model in stats.MODELS:
            for seed in stats.SEEDS:
                for uid, cluster in CLUSTERS.items():
                    accumulator.add(model, uid, cluster, seed, ORIGIN, y,
                                    {'global': y + 1, 'full_ft': y + 0.2, 'l2sp': y + 0.1})
                for cluster, n in enumerate((41, 41, 36, 18, 20)):
                    for method in ('full_ft', 'l2sp'):
                        sizes[(model, method, cluster, seed)] = n
        result = accumulator.finalize(sizes)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(len(result['cells']), 80)
        for row in result['cells']:
            n = (41, 41, 36, 18, 20)[row['cluster']]
            self.assertEqual(row['actual_local_train_n'], n)
            self.assertEqual(row['n0'], 75)
            self.assertAlmostEqual(row['nominal_size_factor'], n / (n + 75))
        self.assertEqual({r['actual_local_train_n'] for r in result['cells'] if r['cluster'] == 3}, {18})

    def test_320_cluster_192_seed_64_summary_and_missing_seed_preserved(self):
        rows = [canonical_row(model, method, uid, cluster, seed, 1 if method == 'global' else 0.5)
                for model in stats.MODELS for method in stats.OUTPUTS for uid, cluster in ELIGIBLE.items() for seed in stats.SEEDS]
        complete = stats.summarize(rows, ELIGIBLE)
        self.assertEqual(len(complete['summary']), 64)
        self.assertEqual(len(complete['seed_summary']), 192)
        self.assertEqual(len(complete['cluster_summary']), 320)
        self.assertTrue(complete['primary_complete'])
        chosen = next(r for r in rows if r['model'] == 'dlinear' and r['method'] == 'scratch' and r['cluster'] == 4)
        rows.remove(chosen)
        partial = stats.summarize(rows, ELIGIBLE)
        row = next(r for r in partial['summary'] if (r['model'], r['method']) == ('dlinear', 'scratch'))
        self.assertEqual(row['expected_customers'], 153)
        self.assertEqual(row['complete_customers'], 152)
        self.assertIsNone(row['mean_customer_mae'])
        self.assertFalse(partial['primary_complete'])
        self.assertEqual(len(partial['customer']), 153 * 64)

    def test_zero_signed_and_no_0div0_substitution(self):
        y = np.array([[0.0, 0.0, -2.0, 4.0]])
        p = np.array([[0.0, 1.0, 1.0, -4.0]])
        rows = diagnostic.bin_contributions(y, p, 2.0)
        self.assertEqual(sum(r['target_count'] for r in rows), 4)
        self.assertAlmostEqual(sum(r['mae_contribution'] for r in rows), 3.0)
        self.assertAlmostEqual(sum(r['smape_contribution'] for r in rows), 150.0)
        zero_zero = next(r for r in rows if r['target_bin'] == 'ZERO' and r['prediction_sign'] == 'ZERO')
        self.assertEqual(zero_zero['smape_contribution'], 0.0)
        negative = next(r for r in rows if r['target_bin'] == 'NEGATIVE' and r['prediction_sign'] == 'POSITIVE')
        self.assertEqual(negative['target_count'], 1)
        with self.assertRaises(Exception):
            diagnostic.bin_contributions(y, np.full_like(y, np.nan), 2.0)
        undefined = diagnostic.target_masks(y, None)
        self.assertEqual(int(undefined['SMALL_POSITIVE'].sum()), 0)
        self.assertEqual(int(undefined['OTHER_POSITIVE'].sum()), 1)

    def test_failed_nonfinite_prediction_keeps_original_rows(self):
        y = np.zeros((1, 24))
        p = np.full((1, 24), np.nan)
        result = stats.score_customer_block('dlinear', 'U1', 4, 42, ORIGIN, y,
            {'global': y, 'scratch': p, 'full_ft': None, 'l2sp': None}, {'cells': []})
        self.assertEqual(len(result['customer_seed']), 8)
        scratch = next(r for r in result['customer_seed'] if r['method'] == 'scratch')
        self.assertIsNone(scratch['mae'])
        self.assertEqual(scratch['target_count'], 24)
        self.assertEqual(next(r for r in result['coverage'] if r['method'] == 'scratch')['model_failure_target_count'], 24)

    def test_diagnostic_exact_zero_blend_and_structural_fallback(self):
        y = np.ones((1, 24))
        cal = {'cells': [{'model': 'dlinear', 'method': m, 'cluster': 4,
                         'status': 'COMPLETE', 'technical_only': False,
                         'lambda_fixed': 0.0, 'lambda_hierarchical': 0.0} for m in ('full_ft', 'l2sp')]}
        out = diagnostic.resolved_outputs('dlinear', 4,
            {'global': y, 'scratch': y, 'full_ft': y + 2, 'l2sp': y + 3}, {}, cal)
        self.assertTrue(np.array_equal(out['l2sp_hierarchical'], y))
        with self.assertRaises(Exception):
            diagnostic.resolved_outputs('dlinear', 4,
                {'global': y, 'scratch': y, 'full_ft': y + 2, 'l2sp': y},
                {'full_ft': {'status': 'STRUCTURAL_GLOBAL_FALLBACK'}}, cal)


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.support = {'ordered_test_customers': ['U1', 'U2'],
                        'customer_key_target_digests': {'U1': 'a' * 64, 'U2': 'b' * 64},
                        'target_counts': {'U1': 24, 'U2': 240}}
    def row(self, uid, value):
        return {'model': 'dlinear', 'method': 'l2sp_fixed', 'customer': uid, 'cluster': 0,
                'status': 'COMPLETE', 'expected_seeds': '42,123,777', 'seeds_complete': 3,
                'technical_only': False, 'key_target_digest': self.support['customer_key_target_digests'][uid],
                'target_count_per_seed': self.support['target_counts'][uid],
                'mae': value, 'rmse': value, 'smape': value}
    def test_customer_equal_not_time_pool_and_gain_undefined(self):
        old, new = [self.row('U1', 10), self.row('U2', 1000)], [self.row('U1', 5), self.row('U2', 1005)]
        rows = comparison.pair_customer_tables(old, new, self.support, models=('dlinear',), outputs=('l2sp_fixed',))
        result = comparison._summarize_pairs(rows, 2)
        self.assertEqual(result['mean_customer_difference_k5_minus_k3_mae'], 0)
        self.assertEqual(result['mean_customer_k5_mae'], 505)
        self.assertEqual(result['improved_customers'], 1)
        self.assertEqual(result['harmed_customers'], 1)
        old[0]['mae'] = old[0]['rmse'] = old[0]['smape'] = 0
        rows = comparison.pair_customer_tables(old, new, self.support, models=('dlinear',), outputs=('l2sp_fixed',))
        self.assertIsNone(rows[0]['relative_gain_k5_vs_k3_mae_pct'])
        self.assertEqual(rows[0]['relative_gain_undefined_reason'], 'K3_MAE_ZERO')
        self.assertTrue(rows[0]['harmed'])
    def test_missing_and_nonfinite_not_available_only(self):
        old = [self.row('U1', 1), self.row('U2', 2)]
        bad = self.row('U1', 0.5)
        bad['mae'] = 'nan'
        rows = comparison.pair_customer_tables(old, [bad], self.support, models=('dlinear',), outputs=('l2sp_fixed',))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['k5_problem'], 'NONFINITE_OR_MISSING_METRIC')
        self.assertEqual(rows[1]['k5_problem'], 'MISSING_ROW')
        result = comparison._summarize_pairs(rows, 2)
        self.assertEqual(result['expected_customers'], 2)
        self.assertEqual(result['missing_or_failed_customers'], 2)
        self.assertIsNone(result['mean_customer_k5_mae'])
    def test_key_target_mismatch_retained_as_failed_pair(self):
        old = [self.row('U1', 1), self.row('U2', 2)]
        new = copy.deepcopy(old)
        new[0]['key_target_digest'] = 'c' * 64
        rows = comparison.pair_customer_tables(old, new, self.support, models=('dlinear',), outputs=('l2sp_fixed',))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['k5_problem'], 'KEY_TARGET_SUPPORT_MISMATCH')
        self.assertIsNone(comparison._summarize_pairs(rows, 2)['mean_customer_k5_mae'])


class ActualSupportFixture:
    def __init__(self, root):
        self.root, self.source, self.run = root, root / 'k3', root / 'k5'
        self.source.mkdir(); self.run.mkdir(); (self.run / 'calibration').mkdir()
        self.ids = list(CLUSTERS); self.clusters = CLUSTERS; self.allow_test = True
        self.orig = {uid: {'origins_ns': ORIGIN.copy() if uid in ELIGIBLE else np.empty(0, np.int64),
                          'y': np.ones((1, 24)) if uid in ELIGIBLE else np.empty((0, 24))} for uid in self.ids}
        self.digest = 'd' * 64; self.keys_digest = 'e' * 64
        self.contract = {'ordered_ids': self.ids, 'execution_fingerprint': comparison.ACCEPTED_K3}
        self.support = {'expected_customer_clusters': {u: c % 3 for u, c in ELIGIBLE.items()},
                        'original_key_digest': self.keys_digest,
                        'customer_key_target_digests': {u: stats.canonical_block(u, self.orig[u]['origins_ns'], self.orig[u]['y'])[2] for u in ELIGIBLE}}
        dump_json(self.source / 'EXECUTION_CONTRACT.json', self.contract)
        dump_json(self.source / 'EXECUTION_AUDIT.json', {'status': 'PASS'})
        dump_json(self.run / 'EXECUTION_CONTRACT.json', {'status': 'FROZEN_BEFORE_TEST',
            'created_before_this_run_test_values_opened': True, 'execution_fingerprint': 'f' * 64})
        dump_json(self.run / 'calibration/CALIBRATION.json', {'cells': [], 'fixture': True})
        dump_json(self.run / 'TEST_RELEASE_GATE.json', {'eligible_models': ['dlinear'],
            'calibration_sha256': file_identity(self.run / 'calibration/CALIBRATION.json')['sha256']})
        self.job = self.source / 'jobs/dlinear_seed42_global_all'; self.job.mkdir(parents=True)
        self.bank_dir = self.job / 'predictions/test'; self.bank_dir.mkdir(parents=True)
        spec = {'model': 'dlinear', 'seed': 42, 'method': 'global', 'cluster': None,
                'fingerprint': '1' * 64, 'ids': self.ids, 'technical_only': False}
        dump_json(self.job / 'FORECAST_JOB.json', spec)
        dump_json(self.job / 'training_summary.json', {'status': 'COMPLETE', 'technical_only': False,
            'fingerprint': spec['fingerprint'], 'best_state_sha256': '2' * 64})
        files = {}
        for uid in ELIGIBLE:
            original = self.orig[uid]; path = self.bank_dir / (uid + '.npz')
            write_npz(path, origins_ns=original['origins_ns'], y=original['y'], prediction=original['y'],
                      customer_id=np.array(uid), unit=np.array('kWh'), role=np.array('test'), job_fingerprint=np.array(spec['fingerprint']))
            files[uid] = {'relative_path': path.name, **file_identity(path),
                          'key_target_digest': array_hash(original['origins_ns'].astype('<i8'), original['y'].astype('<f8'))}
        self.manifest = {'status': 'COMPLETE', 'role': 'test', 'unit': 'kWh', 'technical_only': False,
                         'ordered_ids': self.ids, 'job_fingerprint': spec['fingerprint'], 'best_state_sha256': '2' * 64, 'files': files}
        dump_json(self.bank_dir / 'PREDICTION_BANK.json', self.manifest)
    def bank(self, ids, role): return self
    def customer(self, uid): return self.orig[uid]
    def baseline(self, *args):
        return self.source, self.contract, {'evaluation_fingerprint': '3' * 64}, self.support, {}


class SupportAndBudgetTests(unittest.TestCase):
    def test_actual_npz_support_pass_and_target_tamper_even_after_rehash(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = ActualSupportFixture(Path(temp))
            with patch.object(comparison, '_baseline', side_effect=fixture.baseline):
                proof = comparison.verify_k3_test_support(fixture.root, fixture.run, fixture)
                self.assertEqual(proof['verified_customers'], 153)
                self.assertEqual(proof['status'], 'PASS')
                comparison.require_current_support_proof(fixture, fixture.run, fixture, fixture.orig)
                uid = next(iter(ELIGIBLE)); original = fixture.orig[uid]
                changed = original['y'].copy(); changed[0, 0] += 1
                path = fixture.bank_dir / (uid + '.npz')
                write_npz(path, origins_ns=original['origins_ns'], y=changed, prediction=changed,
                          customer_id=np.array(uid), unit=np.array('kWh'), role=np.array('test'), job_fingerprint=np.array('1' * 64))
                fixture.manifest['files'][uid].update(file_identity(path))
                fixture.manifest['files'][uid]['key_target_digest'] = array_hash(original['origins_ns'].astype('<i8'), changed.astype('<f8'))
                dump_json(fixture.bank_dir / 'PREDICTION_BANK.json', fixture.manifest)
                with self.assertRaisesRegex(Exception, 'exact keys/targets'):
                    comparison.verify_k3_test_support(fixture.root, fixture.run, fixture)
                failure = load_json(fixture.run / comparison.SUPPORT_AUDIT_NAME)
                self.assertEqual(failure['status'], 'FAILED')
                self.assertEqual(failure['expected_customers'], 153)
    def test_test_gate_and_calibration_change_block_support(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = ActualSupportFixture(Path(temp))
            dump_json(fixture.run / 'calibration/CALIBRATION.json', {'changed': True})
            with patch.object(comparison, '_baseline', side_effect=fixture.baseline):
                with self.assertRaisesRegex(Exception, 'coefficients changed'):
                    comparison.verify_k3_test_support(fixture.root, fixture.run, fixture)
            self.assertEqual(load_json(fixture.run / comparison.SUPPORT_AUDIT_NAME)['verified_customers'], 0)
    def test_historical_global_cost_not_added_to_new_local_cost(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            jobs = {}
            for method, wall in (('global', 100.0), ('scratch', 7.0)):
                name = 'dlinear_seed42_' + method + ('_all' if method == 'global' else '_c4')
                job = run / 'jobs' / name; job.mkdir(parents=True)
                jobs[name] = {'job_dir': str(job), 'status': 'IMPORTED_VERIFIED' if method == 'global' else 'COMPLETE',
                    'spec': {'model': 'dlinear', 'method': method, 'cluster': None if method == 'global' else 4,
                             'seed': 42, 'max_steps': 20, 'technical_only': False},
                    'summary': {'timing': {'cumulative_wall_seconds': wall}, 'best_step': 10, 'end_step': 20}}
                if method == 'global': dump_json(job / 'REUSE_AUDIT.json', {'status': 'IMPORTED_VERIFIED',
                    'reuse_verification_wall_seconds': 2.0, 'historical_training_wall_seconds': 100.0, 'new_fit_performed': False})
            report = reporting.budget_report(run, jobs, {'models': {'dlinear': {'global_cap': 20, 'local_cap': 20}}})
            categories = report['cost_categories']
            self.assertEqual(categories['historical_Global_generation_not_incurred_by_K5']['seconds_sum'], 100)
            self.assertEqual(categories['current_new_local_fit_ledger']['seconds_sum'], 7)
            self.assertEqual(categories['current_Global_dependency_import_validation']['seconds_sum'], 2)
            self.assertTrue(report['historical_Global_is_excluded_from_current_K5_cost'])
            self.assertFalse(report['budget_automatically_increased'])
            for name, entry in jobs.items():
                dump_json(Path(entry['job_dir']) / 'FORECAST_JOB.json', entry['spec'])
                dump_json(Path(entry['job_dir']) / 'training_summary.json', entry['summary'])
            dump_json(run / 'JOB_REGISTER.json', {'rows': [{'job_id': name, 'status': e['status'],
                'model': e['spec']['model'], 'method': e['spec']['method'], 'seed': 42,
                'cluster': e['spec']['cluster']} for name, e in jobs.items()]})
            (run / 'calibration').mkdir(); (run / 'evaluation').mkdir()
            dump_json(run / 'calibration/CALIBRATION.json', {'cells': [], 'wall_seconds': 3.0})
            dump_json(run / 'evaluation/METRICS.json', {'wall_seconds': 5.0})
            refreshed = reporting.refresh_budget_from_metadata(run, run, {'settings': {'models': {'dlinear': {'global_cap': 20, 'local_cap': 20}}}})
            self.assertEqual(refreshed['cost_categories']['current_DEV_calibration_last_call']['seconds_sum'], 3)
            self.assertEqual(refreshed['cost_categories']['current_evaluation_including_no_fit_diagnostic_last_call']['seconds_sum'], 5)
            self.assertEqual(refreshed['cost_categories']['current_new_local_fit_ledger']['seconds_sum'], 7)
            self.assertEqual(refreshed['refresh_training_or_prediction_calls'], 0)
    def test_production_evaluation_loop_keeps_failed_models_and_writes_nofit(self):
        class Prepared:
            ids = list(CLUSTERS)
            clusters = CLUSTERS
            allow_test = True
            def series(self, uid, role):
                self.role_used_for_threshold = role
                return np.ones(17520), np.ones(17520, dtype=np.uint8)
        prepared = Prepared()
        class Bank:
            keys_digest = 'a' * 64
            summary = {'fixture': True}
            def customer(self, uid):
                y = np.ones((1, 24)) if uid in ELIGIBLE else np.empty((0, 24))
                if uid == 'U1': y[:] = 0
                return {'origins_ns': ORIGIN.copy() if uid in ELIGIBLE else np.empty(0, np.int64),
                        'y': y, 'seasonal_24': y.copy(), 'seasonal_168': y.copy()}
        bank = Bank()
        class Reader:
            def __init__(self, *args): self.failures = {}
            def bank(self, *args): return bank
            def bindings(self): return []
            def read(self, name, uid, original):
                return original['y'] + 0.25, {'status': 'COMPLETE'}
        cal = {'coefficient_fingerprint': 'b' * 64, 'current_lineage_mismatches': {},
               'analysis_partition': 'STORED_SPECTRAL_K5_SEED42',
               'cells': [{'model': model, 'method': method, 'cluster': c,
                          'status': 'COMPLETE', 'technical_only': False,
                          'lambda_fixed': 0.5, 'lambda_hierarchical': 0.25}
                         for model in stats.MODELS for method in ('full_ft', 'l2sp') for c in range(5)]}
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(evaluation, '_Reader', Reader), patch.object(evaluation, '_current_calibration', return_value=cal), \
                 patch.object(comparison, 'require_current_support_proof', return_value={'file_sha256': 'c' * 64}):
                result = evaluation.evaluate_run(prepared, Path(temp), {}, cal, models=('dlinear',))
            self.assertEqual(result['status'], 'PARTIAL')
            self.assertEqual(result['cluster_actual_rows'], 320)
            self.assertEqual(result['seed_actual_rows'], 192)
            self.assertEqual(result['original_quality_customer_n'], 153)
            self.assertTrue(all(r['status'] == 'COMPLETE' for r in result['summary'] if r['model'] == 'dlinear'))
            self.assertTrue(all(r['mean_customer_mae'] is None for r in result['summary'] if r['model'] != 'dlinear'))
            self.assertEqual(result['no_fit_contribution_status'], 'INCOMPLETE')
            report = load_json(Path(temp) / 'evaluation/NOFIT_DIAGNOSTIC.json')
            self.assertFalse(report['customer_removal_or_support_reduction'])
            self.assertEqual(report['files']['TARGET_BIN_CONTRIBUTIONS.csv']['rows'], 960)
            self.assertEqual(report['files']['TRAIN_P10_THRESHOLDS.csv']['rows'], 153)
            self.assertEqual(prepared.role_used_for_threshold, 'train')
            # Exercise the actual post-evaluation file pipeline. The accepted K3
            # loader is mocked to these already checked tiny-window tables; this
            # tests comparison plumbing/partial retention, not K3 production data.
            folder = Path(temp)
            identity_files = {name: {**file_identity(folder / 'evaluation' / name), 'relative_path': 'evaluation/' + name}
                              for name in ('SUPPORT.json', 'CUSTOMER.csv', 'CUSTOMER_SEED.csv', 'SEED_SUMMARY.csv')}
            support = {'status': 'PASS', 'verified_customers': 153,
                'ordered_test_customers': list(ELIGIBLE),
                'customer_key_target_digests': {u: stats.canonical_block(u, bank.customer(u)['origins_ns'], bank.customer(u)['y'])[2] for u in ELIGIBLE},
                'target_counts': {u: 24 for u in ELIGIBLE},
                'source_evaluation_fingerprint': result['evaluation_fingerprint'],
                'source_evaluation_files': identity_files}
            dump_json(folder / comparison.SUPPORT_AUDIT_NAME, support)
            with patch.object(comparison, '_baseline', return_value=(folder, {}, result, {}, identity_files)):
                paired = comparison.post_evaluate_comparison(folder, folder)
            self.assertEqual(paired['status'], 'INCOMPLETE')
            self.assertEqual(paired['tables']['SUMMARY_64.csv']['rows'], 64)
            self.assertEqual(paired['tables']['SEED_SUMMARY.csv']['rows'], 192)
            self.assertEqual(paired['tables']['CUSTOMER.csv']['rows'], 9792)
            self.assertEqual(paired['tables']['CUSTOMER_SEED.csv']['rows'], 29376)
            self.assertTrue(all(r['status'] == 'COMPLETE' for r in paired['summary'] if r['model'] == 'dlinear'))
            self.assertFalse(paired['ci_or_p_values_computed'])

    def test_partial_export_uses_only_K5_namespace_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); area = root / reporting.AREA_RELATIVE
            run = area / 'runs/fixture'; run.mkdir(parents=True)
            dump_json(run / 'STATUS.json', {'status': 'PARTIAL'})
            result = reporting.export_result(root, area, run)
            self.assertEqual(result['artifact_integrity_status'], 'PASS')
            self.assertIn('JEET_R1_EWELD_SPECTRAL_K5_RESULT_', Path(result['zip_path']).name)
            self.assertEqual(result['summary_rows'], 64)
            self.assertEqual(result['budget_refresh_status'], 'REFRESHED_FROM_EXISTING_TEXT_METADATA')
            self.assertEqual(result['scientific_status'], 'NOT_EVALUATED')
            self.assertFalse(result['full_prediction_arrays_included'])


if __name__ == '__main__':
    unittest.main()
