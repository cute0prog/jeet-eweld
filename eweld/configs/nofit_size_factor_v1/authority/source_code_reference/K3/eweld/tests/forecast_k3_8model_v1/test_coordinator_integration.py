"""Synthetic CPU orchestration tests; only native workers/prepared banks are fakes.

No fake backend is shipped in production. Tensor fitting is intentionally outside
these tests; they exercise immutable completion, bounded jobs, stage gates and
portable reuse with small, checksummed prescribed outputs.
"""
from __future__ import annotations
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

BASE = Path(__file__).resolve().parents[1]
BUILD = BASE / 'JEET_R1_EWELD_K3_8MODEL_FORECAST_TOOLS_V1/payload/repository/eweld/code'
if BUILD.is_dir():
    sys.path.insert(0, str(BUILD))
    shared = BASE.parent / 'git_save_fix_work/r3_checks/integration_repo/eweld/code'
    if shared.is_dir(): sys.path.append(str(shared))

from jeet_forecast_v1 import coordinator as c
from jeet_forecast_v1 import protocol, reuse
from jeet_forecast_v1.common import dump_json, load_json, sha256_file, file_identity, write_npz
from jeet_forecast_v1.data import array_hash


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class FakeBank:
    def __init__(self, ids, split, first_days, salt):
        self.ids = list(ids); self.split = split
        self.digest = digest([ids, split, first_days, salt]); self.keys_digest = digest([ids, split])
        self.groups = {u: np.array([i]) for i, u in enumerate(ids)}
        self.n_univariate = len(ids); self.n_multivariate = 1
        self.summary = dict(ids=ids, split=split, windows=len(ids), union_origins=1,
            value_mask_window_digest=self.digest, actual_participating_customers=len(ids),
            unit='kWh', first_days=first_days)

    def customer(self, uid):
        date = {'train': '2018-02-01', 'monitor': '2020-01-01', 'selection': '2020-07-01', 'test': '2021-01-01'}[self.split]
        origins = np.array([np.datetime64(date, 'ns').astype(np.int64)], dtype=np.int64)
        return dict(origins_ns=origins, y=np.ones((1, 24)), seasonal_24=np.ones((1, 24)), seasonal_168=np.ones((1, 24)))

    def prediction_key_digest(self, uid): return digest([uid, self.split, '24h-kWh'])


class FakePrepared:
    def __init__(self):
        self.ids = [f'U{i}' for i in range(1, 157)]
        self.ids_by_cluster = {0: self.ids[:66], 1: self.ids[66:114], 2: self.ids[114:]}
        self.clusters = {u: group for group, ids in self.ids_by_cluster.items() for u in ids}
        self.salt = 'fixed'; self.allow_test = False; self.calls = []
    def bank(self, ids, role, first_days=None):
        self.calls.append(role)
        if role == 'test': raise AssertionError('TEST was opened by a pretest-only test fixture')
        return FakeBank(list(ids), role, first_days, self.salt)
    def audit(self): return {'input_identities': {'cohort': 'c' * 64}, 'test_value_access_allowed': False}


def observed_runtime(gpu_name='synthetic-hardware-one'):
    return dict(python='3.10.11', torch='2.5.1+cu121', neuralforecast='3.1.9',
        **{'pytorch-lightning': '2.5.6'}, numpy='1.26.4', package_versions={'numpy': '1.26.4'},
        cuda_available=False, gpu_name=gpu_name)


def make_coordinator(root, prepared=None):
    obj = c.Coordinator.__new__(c.Coordinator)
    obj.root = Path(root); obj.root.mkdir(parents=True, exist_ok=True)
    obj.revision = 'integration'; obj.area = obj.root / c.AREA
    obj.technical = obj.area / 'technical/fixed'; obj.technical.mkdir(parents=True, exist_ok=True)
    obj.run_dir = obj.area / 'runs/fixed'; obj.run_dir.mkdir(parents=True, exist_ok=True)
    obj.prepared = prepared or FakePrepared()
    obj.authority = {'input_identities': {'baseline_membership_csv_sha256': 'c' * 64}}
    obj.source = {'sha256': 'a' * 64, 'source': 'synthetic_test_fixture'}
    obj.base_settings = protocol.default_settings(); obj.base_settings['device'] = 'cpu'
    obj.settings = copy.deepcopy(obj.base_settings); obj.runtime = observed_runtime()
    obj.draft_fingerprint = 'd' * 64; obj.banks = {}; obj.reuse = None
    obj.pointer = obj.root / '.local/FORECAST_K3_8MODEL_CURRENT.json'
    obj.revision_pointer = obj.area / 'FROZEN_integration.json'
    obj.contract = {'runtime_version_identity': protocol.runtime_version_identity(obj.runtime), 'status': 'FROZEN_BEFORE_TEST'}
    dump_json(obj.run_dir / 'EXECUTION_CONTRACT.json', obj.contract)
    dump_json(obj.revision_pointer, {'contract_sha256': sha256_file(obj.run_dir / 'EXECUTION_CONTRACT.json')})
    return obj


class NativeWorkerFixture:
    def __init__(self, owner): self.owner = owner; self.calls = []; self.fail_train = set()
    def __call__(self, root, evidence, kind, **payload):
        spec = payload.get('spec', {})
        self.calls.append((kind, spec.get('job_id')))
        if kind == 'runtime': return observed_runtime()
        if kind == 'shape':
            records = [{'model': model, 'scope': scope, 'status': 'PASS'}
                for model in protocol.MODELS for scope in ('global', 'c0', 'c1', 'c2')]
            result = {'status': 'PASS', 'records': records, 'synthetic_fixture': True, 'real_native_execution_claimed': False}
            dump_json(Path(payload['output_directory']) / 'SHAPE_TRANSFER_REPORT.json', result)
            return result
        if kind == 'train':
            if spec['job_id'] in self.fail_train: raise RuntimeError('Synthetic native worker failure')
            folder = Path(payload['job_directory']); folder.mkdir(parents=True, exist_ok=True)
            state = folder / 'best_state.pt'
            state.write_bytes(('NOT_A_REAL_CHECKPOINT:' + spec['fingerprint']).encode())
            summary = dict(status='COMPLETE', fingerprint=spec['fingerprint'], model=spec['model'], method=spec['method'], seed=spec['seed'],
                technical_only=spec['technical_only'], best_state_sha256=sha256_file(state), best_state_path=str(state),
                best_step=spec['max_steps'], end_step=spec['max_steps'], best_monitor_loss=0.,
                actual_local_train_customers=len(spec['ids']), stop_reason='synthetic_fixture', fit_contract={'max_steps': spec['max_steps']})
            dump_json(folder / 'job_identity.json', {'fingerprint': spec['fingerprint']})
            dump_json(folder / 'training_summary.json', summary)
            return summary
        if kind == 'predict_test': raise AssertionError('Test prediction was unexpectedly released')
        if kind != 'predict_selection': raise AssertionError(kind)
        bank = self.owner.bank(spec['ids'], 'selection', 7 if spec['technical_only'] else None)
        directory = Path(payload['bank_directory']); directory.mkdir(parents=True, exist_ok=True)
        files = {}
        for uid in bank.ids:
            original = bank.customer(uid)
            path = directory / (uid + '.npz')
            write_npz(path, origins_ns=original['origins_ns'], y=original['y'], prediction=original['y'],
                customer_id=np.array(uid), role=np.array('selection'), unit=np.array('kWh'), job_fingerprint=np.array(spec['fingerprint']))
            files[uid] = dict(relative_path=path.name, **file_identity(path), origins=1,
                key_target_digest=array_hash(original['origins_ns'].astype('<i8'), original['y'].astype('<f8')),
                key_digest=bank.prediction_key_digest(uid))
        result = dict(status='COMPLETE', role='selection', job_fingerprint=spec['fingerprint'], input_digest=bank.digest,
            ordered_ids=bank.ids, best_state_sha256=payload['training_summary']['best_state_sha256'],
            files=files, unit='kWh', technical_only=spec['technical_only'], customers=len(files), origins=len(files))
        dump_json(directory / 'PREDICTION_BANK.json', result)
        return result


class CoordinatorIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'pc_one'; self.coord = make_coordinator(self.root)
        self.native = NativeWorkerFixture(self.coord)
        self.patch = mock.patch.object(c, 'worker_call', self.native)
        self.patch.start(); self.addCleanup(self.patch.stop)
        self.quiet = contextlib.redirect_stdout(io.StringIO()); self.quiet.__enter__(); self.addCleanup(self.quiet.__exit__, None, None, None)

    def test_job_limit_retains_all_240_paths_without_fake_failures(self):
        entries, report = self.coord.train_paths(job_limit=1)
        self.assertEqual(len(entries), 240); self.assertEqual(report['expected_paths'], 240)
        self.assertEqual(report['completed_paths'], 1); self.assertEqual(report['status'], 'PARTIAL')
        self.assertTrue(report['job_limit_reached']); self.assertEqual(report['failed_attempts_this_call'], [])
        self.assertEqual(sum(e['status'] == 'MISSING' for e in entries.values()), 239)
        self.assertEqual(sum(kind == 'train' for kind, _ in self.native.calls), 1)
        self.assertNotIn('test', self.coord.prepared.calls)

    def test_complete_fit_is_not_overwritten_when_continuing_next_job(self):
        self.coord.train_paths(models=('dlinear',), seeds=(42,), job_limit=1)
        folder = self.coord.run_dir / 'jobs/dlinear_seed42_global_all'
        before = {name: file_identity(folder / name) for name in ('best_state.pt', 'training_summary.json')}
        self.coord.train_paths(models=('dlinear',), seeds=(42,), job_limit=1)
        self.assertEqual(before, {name: file_identity(folder / name) for name in before})
        self.assertEqual(self.native.calls.count(('train', 'dlinear_seed42_global_all')), 1)
        self.assertEqual(self.native.calls.count(('train', 'dlinear_seed42_scratch_c0')), 1)

    def test_real_fit_failure_remains_failure_and_dependents_are_unattempted(self):
        self.native.fail_train.add('dlinear_seed42_global_all')
        entries, report = self.coord.train_paths(models=('dlinear',), seeds=(42,))
        self.assertEqual(entries['dlinear_seed42_global_all']['status'], 'FAILED')
        self.assertEqual(report['structural_global_fallback'], 0)
        self.assertEqual(sum(e['status'] == 'BLOCKED_GLOBAL_DEPENDENCY' for e in entries.values()), 6)
        self.assertEqual(sum(kind == 'train' for kind, _ in self.native.calls), 4)
        self.assertEqual(len(report['failed_attempts_this_call']), 1)
        self.assertFalse(any('full_ft' in (name or '') or 'l2sp' in (name or '') for kind, name in self.native.calls if kind == 'train'))

    def test_scientific_spec_change_rejected_without_overwrite(self):
        self.coord.resolved(refresh=True)
        entries = self.coord.entries(); item = entries['dlinear_seed42_global_all']
        self.coord.ensure_spec(item, entries)
        path = Path(item['job_dir']) / 'FORECAST_JOB.json'; previous = file_identity(path)
        self.coord.prepared.salt = 'changed-values'; self.coord.banks.clear()
        with self.assertRaisesRegex(c.ForecastError, 'Job identity changed'):
            self.coord.ensure_spec(item, entries)
        self.assertEqual(previous, file_identity(path))

    def test_anchor_relocation_preserves_scientific_job_and_completed_bytes(self):
        self.coord.train_paths(models=('dlinear',), seeds=(42,), job_limit=1)
        entries = self.coord.entries(); adaptation = entries['dlinear_seed42_full_ft_c0']
        original = self.coord.ensure_spec(adaptation, entries)
        old_state = file_identity(self.coord.run_dir / 'jobs/dlinear_seed42_global_all/best_state.pt')
        destination = Path(self.tmp.name) / 'pc_two'; shutil.copytree(self.root, destination)
        moved = make_coordinator(destination); moved.resolved(refresh=True)
        moved_entries = moved.entries()
        new = moved.ensure_spec(moved_entries['dlinear_seed42_full_ft_c0'], moved_entries)
        self.assertEqual(original['fingerprint'], new['fingerprint'])
        self.assertNotEqual(original['anchor_state_path'], new['anchor_state_path'])
        self.assertEqual(old_state, file_identity(moved.run_dir / 'jobs/dlinear_seed42_global_all/best_state.pt'))
        self.assertEqual(protocol.runtime_version_identity(observed_runtime('GPU-one')), protocol.runtime_version_identity(observed_runtime('GPU-two')))

    def test_missing_three_seed_evidence_keeps_test_reader_sealed(self):
        with mock.patch.object(c, 'PreparedInputs', side_effect=AssertionError('TEST reader opened')):
            result = self.coord.evaluate()
        self.assertEqual(result['status'], 'PARTIAL'); self.assertEqual(result['eligible_models'], [])
        self.assertFalse(result['test_values_opened']); self.assertNotIn('test', self.coord.prepared.calls)
        self.assertEqual(sum(kind == 'predict_test' for kind, _ in self.native.calls), 0)
        with self.assertRaisesRegex(c.ForecastError, 'Pretest coordinator cannot open TEST'):
            self.coord.bank(self.coord.prepared.ids, 'test')

    def test_smoke_is_reentrant_and_acceptance_detects_changed_prediction(self):
        # Real orchestration/statistics with tiny prescribed native-worker outputs.
        self.coord.contract = None
        first = self.coord.smoke(); self.assertEqual(first['status'], 'COMPLETE')
        calibration = self.coord.technical / 'calibration/CALIBRATION.json'
        accepted = self.coord.technical / 'SMOKE_ACCEPTED.json'
        prior_hashes = [file_identity(calibration), file_identity(accepted)]
        calls = [row for row in self.native.calls if row[0] in ('train', 'predict_selection')]
        self.assertEqual(len(calls), 64)
        second = self.coord.smoke(); self.assertTrue(second['reused_verified'])
        self.assertEqual(prior_hashes, [file_identity(calibration), file_identity(accepted)])
        self.assertEqual(calls, [row for row in self.native.calls if row[0] in ('train', 'predict_selection')])
        bad = self.coord.technical / 'jobs/dlinear_seed42_global_all/predictions/selection/U1.npz'
        bad.write_bytes(bad.read_bytes() + b'changed')
        with self.assertRaisesRegex(c.ForecastError, 'Prediction bytes changed'):
            self.coord.verify_technical_acceptance()

    def test_interrupted_completed_fit_import_retries_identical_bytes_only(self):
        self.coord.train_paths(models=('dlinear',), seeds=(42,), job_limit=1)
        original = self.coord.run_dir / 'jobs/dlinear_seed42_global_all'
        spec = load_json(original / 'FORECAST_JOB.json')
        destination = Path(self.tmp.name) / 'imported_job'
        register = reuse.inventory(original)
        copyfile = reuse.shutil.copyfile; counter = {'n': 0}
        def stop_on_second(source, target):
            counter['n'] += 1
            if counter['n'] == 2: raise PermissionError('Synthetic scanner interruption')
            return copyfile(source, target)
        with mock.patch.object(reuse.shutil, 'copyfile', side_effect=stop_on_second):
            with self.assertRaises(PermissionError): reuse.try_import_completed(spec, destination, register)
        self.assertTrue((destination / 'REUSE_IMPORT_PLAN.json').is_file())
        self.assertTrue((destination / 'best_state.pt').is_file())
        self.assertFalse((destination / 'training_summary.json').exists())
        fresh_register = {'candidates': []}
        result = reuse.try_import_completed(spec, destination, fresh_register)
        self.assertTrue(result['reused']); self.assertEqual(result['reuse_kind'], 'EXACT_COMPLETED_FIT_NOT_OPTIMIZER_RESUME')
        self.assertFalse(load_json(destination / 'REUSE_AUDIT.json')['optimizer_resume_claimed'])
        self.assertEqual(file_identity(original / 'best_state.pt'), file_identity(destination / 'best_state.pt'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
