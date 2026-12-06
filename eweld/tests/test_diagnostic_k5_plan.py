"""Bounded fixtures for K5 planning. No model, GPU or raw-data dependency."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

MODULE = Path(__file__).resolve().parents[1] / 'code/jeet_diagnostic_v1/k5_plan.py'
SPEC = importlib.util.spec_from_file_location('k5_plan_fixture', MODULE)
k5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(k5)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def fixture_contract():
    fields = ('history', 'horizon', 'origin_stride_hours', 'cutoff_hour', 'unit', 'splits',
              'hourly_aggregation', 'primary_window_policy', 'history_presence_fraction',
              'target_presence_fraction', 'mask_meaning', 'negative_value_policy',
              'zero_value_policy', 'prediction_clipping', 'fixed_lr_schedule',
              'sampling_policy', 'calibration')
    settings = {k: 'fixture' for k in fields}
    settings['models'] = {m: {'global_cap': 5000, 'local_cap': 2000} for m in k5.MODELS}
    return {'execution_fingerprint': k5.ACCEPTED_K3,
            'ordered_ids': [f'U{i}' for i in range(1, 157)],
            'preparation_identity': {'preparation_fingerprint': 'p' * 64,
                                     'cohort_fingerprint': 'c' * 64},
            'settings': settings}


def assignment_bytes(swap=False, seed=42):
    labels = [c for c, n in enumerate(k5.K5_SIZES) for _ in range(n)]
    if swap:
        labels[0], labels[41] = labels[41], labels[0]
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['unique_id', 'method', 'seed', 'cluster_label'])
    for i, label in enumerate(labels, 1):
        writer.writerow([f'U{i}', 'spectral_nn_k05', seed, label])
    return stream.getvalue().encode('utf-8')


def comparison_fixture(root, run='one', swap=False, correct_identity=True, manifest=True):
    folder = root / 'eweld/results/cluster_compare_v1/runs' / run
    assignment = folder / 'tables/assignments.csv'
    assignment.parent.mkdir(parents=True, exist_ok=True)
    assignment.write_bytes(assignment_bytes(swap=swap))
    write_json(folder / 'INPUTS.json', fixture_contract()['preparation_identity'] if correct_identity else
               {'preparation_fingerprint': 'wrong', 'cohort_fingerprint': 'wrong'})
    if manifest:
        write_json(folder / 'MANIFEST.json', {'files': [{'path': 'tables/assignments.csv',
                                                       'sha256': hashlib.sha256(assignment.read_bytes()).hexdigest()}]})
    return assignment


class K5PlanTests(unittest.TestCase):
    def test_exact_cohort_and_seed_required(self):
        contract = fixture_contract()
        good = k5.parse_membership_csv(assignment_bytes(), 'assignments.csv', contract['ordered_ids'])
        self.assertEqual(good['cluster_sizes'], [41, 41, 36, 18, 20])
        with self.assertRaises(ValueError):
            k5.parse_membership_csv(assignment_bytes(seed=123), 'assignments.csv', contract['ordered_ids'])
        changed = contract['ordered_ids'][:-1] + ['U999']
        with self.assertRaises(ValueError):
            k5.parse_membership_csv(assignment_bytes(), 'assignments.csv', changed)

    def test_sizes_do_not_replace_manifest_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = comparison_fixture(root, manifest=False)
            result = k5.find_membership(root, fixture_contract(), p)
            self.assertIsNone(result['selected'])
            self.assertEqual(result['status'], 'STORED_MEMBERSHIP_OR_PROVENANCE_MISSING')

    def test_saved_assignment_binds_hash_and_local_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = comparison_fixture(root)
            result = k5.find_membership(root, fixture_contract(), p)
            self.assertEqual(result['status'], 'VERIFIED_STORED_SPECTRAL_K5_SEED42')
            self.assertEqual(result['selected'][1], p.read_bytes())
            self.assertTrue(result['selected'][0]['manifest_binding_documents'])
            self.assertTrue(result['selected'][0]['matching_identity_documents'])

    def test_other_run_identity_cannot_validate_wrong_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            comparison_fixture(root, run='wrong', correct_identity=False)
            # A sibling only has matching metadata; it has no membership.
            sibling = root / 'eweld/results/cluster_compare_v1/runs/other'
            write_json(sibling / 'INPUTS.json', fixture_contract()['preparation_identity'])
            result = k5.find_membership(root, fixture_contract())
            self.assertIsNone(result['selected'])
            self.assertFalse(result['candidate_summaries'][0]['provenance_verified'])

    def test_ambiguous_valid_saved_assignments_not_auto_selected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            comparison_fixture(root, run='one')
            comparison_fixture(root, run='two', swap=True)
            result = k5.find_membership(root, fixture_contract())
            self.assertEqual(result['status'], 'AMBIGUOUS_VERIFIED_ASSIGNMENTS')
            self.assertIsNone(result['selected'])

    def test_archive_discovery_retains_exact_membership(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            returns = root / 'eweld/results/returns'
            returns.mkdir(parents=True)
            payload = assignment_bytes()
            with zipfile.ZipFile(returns / 'JEET_EWELD_CLUSTER_COMPARE_RESULT_fixture.zip', 'w') as z:
                z.writestr('run/tables/assignments.csv', payload)
                z.writestr('run/INPUTS.json', json.dumps(fixture_contract()['preparation_identity']))
                z.writestr('MANIFEST.json', json.dumps({'files': [{'path': 'run/tables/assignments.csv', 'sha256': hashlib.sha256(payload).hexdigest()}]}))
            result = k5.find_membership(root, fixture_contract())
            self.assertEqual(result['status'], 'VERIFIED_STORED_SPECTRAL_K5_SEED42')
            self.assertEqual(result['selected'][1], payload)

    def test_plan_is_not_training_or_global_reuse_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'eweld/results/forecast_k3_8model_v1/runs/accepted'
            write_json(run / 'EXECUTION_CONTRACT.json', fixture_contract())
            write_json(run / 'RUN_STATUS.json', {'status': 'COMPLETE'})
            original = (run / 'EXECUTION_CONTRACT.json').read_bytes()
            (root / '.env').write_text('fixture_secret_not_for_export', encoding='utf-8')
            module = root / 'eweld/code/jeet_forecast_v1/protocol.py'
            module.parent.mkdir(parents=True)
            module.write_text('# fixture code\n', encoding='utf-8')
            comparison_fixture(root)
            output = root / 'eweld/results/diagnostic_fixture/plan'
            plan = k5.build_plan(root, run, None, output)
            self.assertEqual(plan['status'], 'PLAN_INPUTS_MISSING')
            self.assertFalse(plan['training_runner_implemented'])
            self.assertEqual(plan['new_fit_count'], 0)
            self.assertEqual(plan['new_predict_count'], 0)
            self.assertEqual(plan['new_cluster_fit_count'], 0)
            self.assertEqual(plan['Global_reuse']['verified_reuses'], 0)
            self.assertEqual(plan['planned_counts']['new_local_fits'], 360)
            self.assertEqual(plan['planned_counts']['total_neural_states'], 384)
            self.assertFalse(plan['test_prediction_arrays_opened'])
            self.assertEqual(original, (run / 'EXECUTION_CONTRACT.json').read_bytes())
            copied = list((output / 'source_snapshot').rglob('*'))
            self.assertFalse(any(p.name == '.env' for p in copied))
            self.assertTrue((output / 'source_snapshot/eweld/code/jeet_forecast_v1/protocol.py').is_file())

    def test_output_in_accepted_run_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'eweld/results/k3/run'
            run.mkdir(parents=True)
            with self.assertRaises(ValueError):
                k5.build_plan(root, run, None, run / 'k5')

    def test_complete_metadata_without_weight_remains_candidate_only(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            job = run / 'jobs/dlinear_seed42_global_all'
            write_json(job / 'FORECAST_JOB.json', {'fingerprint': 'jobfp', 'technical_only': False})
            write_json(job / 'training_summary.json', {'fingerprint': 'jobfp', 'status': 'COMPLETE', 'best_state_sha256': 'abc'})
            write_json(job / 'best_state_identity.json', {'fingerprint': 'jobfp', 'sha256': 'abc'})
            rows = k5._global_candidates(run)
            self.assertEqual(len(rows), 24)
            self.assertEqual(rows[0]['status'], 'RECORDED_COMPLETE_BINARY_MISSING')
            self.assertFalse(rows[0]['global_reuse_verified'])
            (job / 'best_state.pt').write_bytes(b'fixture_not_a_real_checkpoint')
            rows = k5._global_candidates(run)
            self.assertEqual(rows[0]['status'], 'CANDIDATE_DEPENDENCY_PROOF_REQUIRED')
            self.assertFalse(rows[0]['best_binary_rehashed_by_plan'])
            self.assertFalse(rows[0]['global_reuse_verified'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
