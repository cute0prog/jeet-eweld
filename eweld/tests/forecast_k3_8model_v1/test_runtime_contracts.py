"""Authoring-host scientific interface tests. No native model/GPU claims."""
import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import contextlib
import math
import unittest
from unittest import mock


@contextlib.contextmanager
def assert_raises(exception, match=None):
    with unittest.TestCase().assertRaisesRegex(exception, match or ".*"):
        yield


class approx:
    def __init__(self, value, abs=1e-12):
        self.value, self.absolute = value, abs
    def __eq__(self, other):
        return math.isclose(float(other), float(self.value), rel_tol=1e-6, abs_tol=self.absolute)


def parameterize(name, values):
    def decorate(function):
        function.parameters = (name, values)
        return function
    return decorate


BASE = Path(__file__).resolve().parents[1]
PACKAGE = BASE / 'JEET_R1_EWELD_K3_8MODEL_FORECAST_TOOLS_V1/payload/repository/eweld/code/jeet_forecast_v1'
if (PACKAGE / 'runtime.py').is_file():
    specification = importlib.util.spec_from_file_location('forecast_runtime_under_test', PACKAGE / 'runtime.py')
    r = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = r
    specification.loader.exec_module(r)
else:
    from jeet_forecast_v1 import runtime as r
SOURCE = Path(r.__file__).resolve().parent / 'vendor/jeet_original'


def job(model='dlinear', method='global', **kwargs):
    value = dict(model=model, method=method, seed=42, ids=['U2', 'U10'], fingerprint='fixed-scientific-identity', device='cpu')
    if method in ('full_ft', 'l2sp'):
        value.update(anchor_state_path='same-seed-global.pt', anchor_state_sha256='hash')
    value.update(kwargs)
    return value


def batch(n=2):
    h = np.linspace(-10, 12, 504, dtype=np.float32)[None, :, None]
    h = np.tile(h, (2, 1, n))
    return dict(history=h, mask=np.ones_like(h), target=np.ones((2, 24, n), np.float32),
                target_mask=np.ones((2, 24, n), np.float32))


@parameterize('model', r.MODELS)
def test_original_lr_method_multiplier_and_master_budgets(model):
    expected_lr = .0003 if model == 'patchtst' else .0005 if model in ('tide', 'tsmixer', 'itransformer') else .001
    for method in r.METHODS:
        cfg, fit = r.effective_fit_config(SOURCE, job(model, method))
        assert fit['max_steps'] == (r.LOCKED_GLOBAL_STEPS if method == 'global' else r.LOCKED_LOCAL_STEPS)[model]
        assert fit['alpha'] == (r.LOCKED_ALPHA[model] if method == 'l2sp' else 0.)
        assert fit['learning_rate'] == approx(expected_lr * (.2 if method in ('full_ft', 'l2sp') else 1.))
        assert fit['val_check_steps'] == (200 if method == 'global' else 100)
        assert fit['early_stop_patience_steps'] == (6 if method == 'global' else 8)
        assert fit['fixed_lr_schedule']['step_size'] == 2500
        assert fit['fixed_lr_schedule']['gamma'] == .5
        assert fit['fixed_ordered_ids'] == ['U2', 'U10']
        assert fit['multivariate'] == (model in ('tsmixer', 'itransformer'))


def test_cap_change_does_not_silently_change_scheduler_or_become_smoke_success():
    with assert_raises(r.TrainingContractError, match='budget revision'):
        r.effective_fit_config(SOURCE, job(max_steps=7000))
    _, changed = r.effective_fit_config(SOURCE, job(max_steps=7000, budget_revision={'version': 2, 'selection': 'MONITOR-before-TEST'}))
    assert changed['fixed_lr_schedule']['step_size'] == 2500
    _, smoke = r.effective_fit_config(SOURCE, job(max_steps=50, technical_only=True))
    assert smoke['val_check_steps'] == 50 and smoke['technical_only']
    with assert_raises(r.TrainingContractError, match='Technical smoke caps'):
        r.effective_fit_config(SOURCE, job(max_steps=51, technical_only=True))
    with assert_raises(r.TrainingContractError, match='budget revision'):
        r.effective_fit_config(SOURCE, job('patchtst', 'l2sp', alpha=.0001))


def test_local_methods_share_cap_patience_but_keep_source_lr_distinction():
    values = [r.effective_fit_config(SOURCE, job('nhits', method))[1] for method in ('scratch', 'full_ft', 'l2sp')]
    assert {v['max_steps'] for v in values} == {4000}
    assert {v['val_check_steps'] for v in values} == {100}
    assert {v['early_stop_patience_steps'] for v in values} == {8}
    assert values[0]['learning_rate'] == values[1]['learning_rate'] * 5
    assert values[1]['learning_rate'] == values[2]['learning_rate']


def test_mask95_exact_boundary_and_signed_zero_values_preserved():
    sample = batch(1)
    sample['history'][:, :25, :] = 0
    sample['mask'][:, :25, :] = 0
    sample['history'][:, 30, :] = -9
    sample['history'][:, 31, :] = 0
    checked = r.validate_array_batch(sample)
    assert checked['history'][0, 30, 0] == -9
    assert checked['mask'][0, 31, 0] == 1
    sample['mask'][:, 25, :] = 0
    sample['history'][:, 25, :] = 0
    with assert_raises(r.TrainingContractError, match='95%'):
        r.validate_array_batch(sample)


@parameterize('defect', ('missing_storage_nonzero', 'nan', 'mask_half', 'partial_target', 'target_nonzero_unavailable'))
def test_invalid_masks_and_unapproved_values_fail_closed(defect):
    sample = batch()
    if defect == 'missing_storage_nonzero':
        sample['mask'][0, 0, 0] = 0
    elif defect == 'nan':
        sample['history'][0, 0, 0] = np.nan
    elif defect == 'mask_half':
        sample['mask'][0, 0, 0] = .5
    elif defect == 'partial_target':
        sample['target'][0, 0, 0] = 0
        sample['target_mask'][0, 0, 0] = 0
    elif defect == 'target_nonzero_unavailable':
        sample['target_mask'][0, :, 0] = 0
    with assert_raises(r.TrainingContractError):
        r.validate_array_batch(sample)


def test_panel_union_target_mask_preserves_inactive_channel_without_fake_observation():
    sample = batch(3)
    sample['history'][:, :, -1] = 0
    sample['mask'][:, :, -1] = 0
    sample['target'][:, :, -1] = 0
    sample['target_mask'][:, :, -1] = 0
    checked = r.validate_array_batch(sample)
    assert checked['n_series'] == 3
    assert checked['target_mask'].sum() == 2 * 24 * 2
    assert checked['mask'][:, :, -1].sum() == 0


def test_prediction_input_does_not_read_future_target_or_availability():
    class FuturePoison(dict):
        def __getitem__(self, key):
            assert key not in ('target', 'target_mask'), 'future was accessed'
            return super().__getitem__(key)
        def get(self, key, default=None):
            assert key not in ('target', 'target_mask'), 'future was accessed'
            return super().get(key, default)
    sample = FuturePoison(batch(2))
    checked = r.validate_array_batch(sample, prediction=True)
    assert not checked['target'].any() and not checked['target_mask'].any()
    assert np.array_equal(checked['history'], sample['history'])


def test_transfer_uses_trainable_numel_not_number_of_matching_keys():
    source = {'big': (99,), 'small': (1,), 'buffer': (1000,)}
    target = {'big': (100,), 'small': (1,), 'buffer': (1000,)}
    report = r.transfer_shape_report(source, target, {'big': (100,), 'small': (1,)}, allow_partial=True, minimum_fraction=.5)
    assert report['transferred_parameter_fraction'] == approx(1 / 101)
    assert report['status'] == 'STRUCTURAL_TRANSFER_FALLBACK'
    assert report['neural_fit_completed'] is False
    assert report['total_parameter_numel'] == 101


def test_transfer_boundary_and_strict_univariate_mismatch():
    source = {'a': (3,), 'b': (7,)}
    target = {'a': (3,), 'b': (3,)}
    report = r.transfer_shape_report(source, target, target, allow_partial=True, minimum_fraction=.5)
    assert report['transferred_parameter_fraction'] == .5
    assert report['status'] == 'COMPATIBLE_TRANSFER'
    strict = r.transfer_shape_report(source, target, target, allow_partial=False, minimum_fraction=1.)
    assert strict['strict_shape_failure'] and strict['status'] != 'COMPATIBLE_TRANSFER'


def test_l2sp_original_equal_tensor_normalization_not_global_weighted_l2():
    anchor = {'small': np.array([2.]), 'large': np.full((100,), 4.), 'frozen': np.ones(3)}
    param = {'small': np.array([3.]), 'large': np.full((100,), 6.), 'frozen': np.ones(3) * 10}
    expected = ((1. / (4. + 1e-8)) + (4. / (16. + 1e-8))) / 2
    assert r.l2sp_numpy_reference(param, anchor, {'small', 'large'}) == approx(expected, abs=1e-14)
    assert r.l2sp_numpy_reference(param, {'bad': np.zeros(1)}) == 0


def test_original_counter_sampler_repeats_same_step_after_restart():
    groups = {f'U{i}': np.arange((i - 1) * 5, i * 5) for i in range(1, 6)}
    original = [r.sample_window_indices(groups, seed=42, global_step=s, series_batch_size=2, windows_batch_size=6) for s in range(9)]
    resumed = [r.sample_window_indices(groups, seed=42, global_step=s, series_batch_size=2, windows_batch_size=6) for s in range(4, 9)]
    for a, b in zip(original[4:], resumed):
        assert np.array_equal(a, b)
    # Last smaller customer batch is retained; two-stage pooling cannot spill to other customers.
    for s in (2, 5, 8):
        assert len(set(original[s] // 5)) == 1


def full_checkpoint(step=400):
    fit = r.effective_fit_config(SOURCE, job())[1]
    identity = dict(fingerprint='run', fit_contract=fit)
    sampler = dict(seed=42, ordered_ids=['U2', 'U10'], data='fixed-digest')
    validations = [dict(global_step=i, monitor_loss=2. - i / 1000.) for i in range(200, step + 1, 200)]
    best = dict(step=validations[-1]['global_step'], loss=validations[-1]['monitor_loss']) if validations else dict(step=None, loss=None)
    audit = dict(best_step=best['step'], best_loss=best['loss'], steps=[dict(global_step=i) for i in range(1, step + 1)], validation_rows=validations)
    checkpoint = dict(jeet_eweld8_identity=identity, global_step=step, state_dict={'x': [1]}, loops={'fit': 'full'},
        optimizer_states=[dict(state={0: {'exp_avg': [1], 'exp_avg_sq': [1]}}, param_groups=[dict(lr=.001)])],
        lr_schedulers=[dict(step_size=2500, gamma=.5, last_epoch=step)],
        jeet_eweld8_rng=dict(python='state', numpy='state', torch='state', cuda=['state'], used_cuda_device_indices=[0]),
        jeet_eweld8_sampler={**sampler, 'next_global_step': step},
        jeet_eweld8_best_info=best, jeet_eweld8_best_state={'x': [1]} if validations else None,
        callbacks={'EWELD.EightModel.TimingBestRNG.v1': audit,
                   'EarlyStopping{monitor=ptl/val_loss}': dict(wait_count=0, best_score=best['loss'], patience=6, stopped_epoch=0)})
    return checkpoint, identity, sampler


def test_resume_qualifies_all_state_including_legitimate_pre_first_monitor():
    for step in (100, 400):
        cp, identity, sampler = full_checkpoint(step)
        report = r.qualify_resume_checkpoint(cp, identity, sampler, device='gpu')
        assert report['status'] == 'PASS'
        assert report['optimizer_scheduler_rng_sampler_loops_callbacks_best_history_restored']
        assert not report['weight_only_warm_restart']
        assert report['best_step'] == (400 if step == 400 else None)


@parameterize('field', ('optimizer', 'scheduler', 'loops', 'cuda_rng', 'sampler_step', 'sampler_data', 'patience', 'monitor_history', 'step_history', 'best_state', 'best_loss', 'identity'))
def test_resume_refuses_incomplete_or_mismatched_trajectory(field):
    cp, identity, sampler = full_checkpoint()
    cp = copy.deepcopy(cp)
    if field == 'optimizer': cp['optimizer_states'] = []
    elif field == 'scheduler': cp['lr_schedulers'][0]['last_epoch'] = 399
    elif field == 'loops': cp['loops'] = {}
    elif field == 'cuda_rng': cp['jeet_eweld8_rng']['cuda'] = None
    elif field == 'sampler_step': cp['jeet_eweld8_sampler']['next_global_step'] = 399
    elif field == 'sampler_data': cp['jeet_eweld8_sampler']['data'] = 'different'
    elif field == 'patience': cp['callbacks']['EarlyStopping{monitor=ptl/val_loss}']['patience'] = 8
    elif field == 'monitor_history': cp['callbacks']['EWELD.EightModel.TimingBestRNG.v1']['validation_rows'] = []
    elif field == 'step_history': cp['callbacks']['EWELD.EightModel.TimingBestRNG.v1']['steps'].pop()
    elif field == 'best_state': cp['jeet_eweld8_best_state'] = None
    elif field == 'best_loss': cp['jeet_eweld8_best_info']['loss'] = .3
    elif field == 'identity': cp['jeet_eweld8_identity']['fingerprint'] = 'wrong'
    with assert_raises(r.TrainingContractError, match='Full-state resume rejected'):
        r.qualify_resume_checkpoint(cp, identity, sampler, device='gpu')


def test_predictor_channel_order_guard_does_not_accept_same_width():
    predictor = r.Predictor.__new__(r.Predictor)
    predictor.batch_size = 2
    predictor.multivariate = True
    predictor.spec = dict(ids=['U2', 'U10'])
    sample = batch(2)
    sample['customer_ids'] = ['U10', 'U2']
    with assert_raises(r.TrainingContractError, match='channel IDs/order'):
        predictor.predict_batch(sample)


def test_scanner_retry_is_bounded_and_does_not_retry_bad_content():
    with mock.patch.object(r.time, 'sleep', return_value=None):
        temporary = mock.Mock(side_effect=[PermissionError('sharing denied'), 'read completed'])
        assert r._retry_io(temporary) == 'read completed'
        assert temporary.call_count == 2
        persistent = mock.Mock(side_effect=PermissionError('still locked'))
        with assert_raises(PermissionError): r._retry_io(persistent)
        assert persistent.call_count == 9
        changed_content = mock.Mock(side_effect=r.TrainingContractError('checksum mismatch'))
        with assert_raises(r.TrainingContractError): r._retry_io(changed_content)
        assert changed_content.call_count == 1


def load_tests(loader, initial, pattern):
    suite = unittest.TestSuite()
    for name, fn in sorted(globals().items()):
        if not name.startswith('test_') or not callable(fn):
            continue
        if hasattr(fn, 'parameters'):
            parameter, values = fn.parameters
            for value in values:
                def invoke(function=fn, argument=value):
                    function(argument)
                suite.addTest(unittest.FunctionTestCase(invoke, description=f'{name}[{value}]'))
        else:
            suite.addTest(unittest.FunctionTestCase(fn, description=name))
    return suite


if __name__ == '__main__':
    unittest.main(verbosity=2)
