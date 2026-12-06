"""Small scientific contract fixtures; no experiment/model fitting is done."""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

try:
    from jeet_forecast_v1 import statistics as s
except ImportError:
    source = Path(__file__).resolve().parents[2] / 'code/jeet_forecast_v1/statistics.py'
    spec = importlib.util.spec_from_file_location('forecast_statistics_under_test', source)
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)


def block(days=1, y=1., start='2020-07-01'):
    origins = np.datetime64(start, 'ns') + np.arange(days) * np.timedelta64(24, 'h')
    return origins.astype(np.int64), np.full((days, 24), y, dtype=np.float64)


def basic_calibration(technical=False):
    a = s.CalibrationAccumulator({'U1': 0, 'U2': 0}, models=('dlinear',))
    seeds = (42,) if technical else s.SEEDS
    for seed in seeds:
        for uid in ('U1', 'U2'):
            o, y = block()
            a.add('dlinear', uid, 0, seed, o, y,
                  {'global': y + 1., 'full_ft': y + .2, 'l2sp': y + 2.})
    return a.finalize({0: 2}, expected_seeds=seeds, technical_only=technical)


def score_all(seeds=s.SEEDS, models=('dlinear',), ids=('U1', 'U2'), technical=False):
    cal = basic_calibration(technical=technical)
    result = {'customer_seed': [], 'monthly': [], 'coverage': [], 'seasonal': [], 'paired_seasonal': []}
    for model in models:
        for uid in ids:
            for seed in seeds:
                o, y = block()
                part = s.score_customer_block(model, uid, 0, seed, o, y,
                    {'global': y + 1., 'scratch': y + .7, 'full_ft': y + .2, 'l2sp': y + 2.},
                    cal, technical_only=technical)
                for k in result: result[k].extend(part[k])
    return result


class MetricAndKeyTests(unittest.TestCase):
    def test_structural_fallback_preserved_for_zero_dev_window_member(self):
        acc = s.CalibrationAccumulator({'U1':0, 'U2':0}, models=('dlinear',))
        origins, y = block()
        for uid, o, t in [('U1', origins, y), ('U2', np.empty(0,np.int64), np.empty((0,24)))]:
            acc.add('dlinear',uid,0,42,o,t,{'global':t+1,'full_ft':t+1,'l2sp':t+1},
                    {'full_ft':'STRUCTURAL_GLOBAL_FALLBACK','l2sp':'STRUCTURAL_GLOBAL_FALLBACK'})
        result=acc.finalize({0:0},expected_seeds=(42,),technical_only=True)
        self.assertEqual(result['status'],'TECHNICAL_ONLY')
        self.assertTrue(all(c['status']=='STRUCTURAL_GLOBAL_FALLBACK' and c['actual_local_train_n']==0 for c in result['cells']))

    def test_zero_and_signed_values_preserved(self):
        y = np.array([0., 0., -2., 2.])
        p = np.array([0., 1., -1., -2.])
        m = s.prediction_metrics(y, p)
        self.assertEqual(m['target_count'], 4)
        self.assertEqual(m['mae'], 1.5)
        self.assertAlmostEqual(m['rmse'], math.sqrt(18/4))
        self.assertAlmostEqual(m['smape'], (0 + 200 + 200/3 + 200)/4)
        self.assertEqual(s.prediction_metrics(np.zeros(3), np.zeros(3))['smape'], 0.)

    def test_nonfinite_shape_and_overflow_fail(self):
        for y, p in [(np.ones(2), np.array([1., np.nan])),
                     (np.ones((2,1)), np.ones((1,2))),
                     (np.array([1e308]), np.array([-1e308]))]:
            with self.assertRaises(s.StatisticsError): s.prediction_metrics(y, p)

    def test_zero_global_gain_is_undefined_not_customer_removed(self):
        g = s.gain_fields(0., 2.)
        self.assertIsNone(g['gain_pct'])
        self.assertEqual(g['gain_undefined_reason'], 'GLOBAL_MAE_ZERO')
        self.assertTrue(g['absolute_harm'])
        self.assertEqual(g['absolute_mae_difference_method_minus_global'], 2.)

    def test_exact_key_target_digest_and_alignment(self):
        o, y = block(2)
        a = s.canonical_block('U1', o, y)[2]
        self.assertEqual(a, s.canonical_block('U1', o.astype('datetime64[ns]'), y)[2])
        self.assertNotEqual(a, s.canonical_block('U2', o, y)[2])
        changed = y.copy(); changed[1,5] = np.nextafter(1., 2.)
        with self.assertRaises(s.StatisticsError): s.require_aligned('U1', o, y, o, changed)
        with self.assertRaises(s.StatisticsError): s.canonical_block('U1', o[::-1], y)
        with self.assertRaises(s.StatisticsError): s.canonical_block('U1', o + s.HOUR_NS, y)
        with self.assertRaises(s.StatisticsError): s.canonical_block('U1', o.astype(float), y)

    def test_raw_is_not_lambda_one_blend(self):
        o, y = block(y=1.)
        g = np.full_like(y, 1e16); a = y.copy()
        cal = {'cells': [{'model': 'dlinear','method':m,'cluster':0,'status':'COMPLETE',
                          'lambda_fixed':1.,'lambda_hierarchical':0.} for m in ('full_ft','l2sp')]}
        r = s.score_customer_block('dlinear','U1',0,42,o,y,
            {'global':g,'scratch':a,'full_ft':a,'l2sp':a},cal)
        by = {x['method']:x for x in r['customer_seed']}
        self.assertEqual(by['full_ft_raw']['mae'], 0.)
        self.assertEqual(by['full_ft_fixed']['mae'], 1.)


class CalibrationTests(unittest.TestCase):
    def test_exact_relative_tolerance_and_smallest_grid_value(self):
        z = np.full((3,21), 2.)
        z[:,0] = 1.0009; z[:,1] = 1.
        self.assertEqual(s.select_fixed_lambda(z)['lambda_fixed'], 0.)
        z[:,0] = 1.0011
        self.assertEqual(s.select_fixed_lambda(z)['lambda_fixed'], .05)

    def test_zero_optimum_only_exact_zeros_eligible(self):
        z = np.ones((3,21)); z[:,4] = 0.; z[:,5] = 0.; z[:,0] = 1e-300
        self.assertEqual(s.select_fixed_lambda(z)['lambda_fixed'], .2)

    def test_one_seed_requires_explicit_technical_mode(self):
        with self.assertRaises(s.StatisticsError): s.select_fixed_lambda(np.ones((1,21)), expected_seeds=(42,))
        r = s.select_fixed_lambda(np.ones((1,21)), expected_seeds=(42,), technical_only=True)
        self.assertFalse(r['primary_three_seed_eligible'])
        self.assertTrue(r['technical_only'])

    def test_hierarchy_finite_denominator_ddof_and_no_gain(self):
        r = s.hierarchical_components(1., [10., None, -2.], 66)
        self.assertEqual(r['finite_gain_seed_count'], 2)
        self.assertEqual(r['f_seed'], .5)
        self.assertEqual(r['sd_ddof'], 1)
        self.assertAlmostEqual(r['sd_gain_pct'], math.sqrt(72))
        self.assertAlmostEqual(r['nominal_size_factor'], 66/141)
        one = s.hierarchical_components(1., [None,10.,None], 66)
        self.assertEqual(one['sd_gain_pct'], 0.)
        self.assertEqual(one['f_seed'], 1.)
        self.assertEqual(one['lambda_hierarchical'], .45)
        none = s.hierarchical_components(1., [None,None,None], 66)
        self.assertEqual(none['lambda_hierarchical'], 0.)
        self.assertEqual(none['effective_size_factor'], 0.)
        self.assertEqual(none['zero_reason'], 'NO_VALID_GAIN')

    def test_hierarchy_matches_original_source_function(self):
        original = Path(s.__file__).resolve().parent / 'vendor/jeet_original/src/jeet_final/stage08_adaptation_shrinkage.py'
        self.assertTrue(original.is_file(), 'Required original source parity fixture is packaged')
        tree = ast.parse(original.read_text(encoding='utf-8-sig'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'hierarchical_lambda')
        ns = {'np': np, 'math': math, 'Sequence': list}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(original), 'exec'), ns)
        for gains in ([5.,10.,-1.], [0.,0.,0.], [np.nan,3.,np.nan], [np.nan]*3):
            for n in (18,42,48,66):
                actual = s.hierarchical_components(.75, gains, n)
                old = ns['hierarchical_lambda'](.75,gains,n,75.,.10,.05)
                self.assertEqual(actual['lambda_hierarchical'],old['lambda_hierarchical'])
                self.assertEqual(actual['f_seed'],old['seed_improvement_frequency'])
                self.assertEqual(actual['effective_size_factor'],old['size_reliability'])
                self.assertEqual(actual['stability_factor'],old['stability_reliability'])

    def test_per_method_coefficients_not_shared(self):
        r = basic_calibration()
        self.assertEqual(r['status'],'COMPLETE')
        cells = {c['method']:c for c in r['cells']}
        self.assertEqual(cells['full_ft']['lambda_fixed'],1.)
        self.assertEqual(cells['l2sp']['lambda_fixed'],0.)
        self.assertEqual(cells['full_ft']['actual_local_train_n'],2)
        json.dumps(r, allow_nan=False)

    def test_o1_row_pooling_is_not_customer_equal_calibration(self):
        a = s.CalibrationAccumulator({'SHORT':0,'LONG':0},models=('dlinear',))
        for seed in s.SEEDS:
            o,y=block(1,y=0.)
            a.add('dlinear','SHORT',0,seed,o,y,{'global':y,'full_ft':y+2,'l2sp':y+2})
            o,y=block(3,y=0.)
            a.add('dlinear','LONG',0,seed,o,y,{'global':y+1,'full_ft':y,'l2sp':y})
        r=a.finalize({0:2})
        self.assertEqual(r['cells'][0]['lambda_fixed'],1.)
        # At lambda0 vs1: O1 scores are .75 vs.50; O2 would be .5 vs1.
        self.assertAlmostEqual(r['cells'][0]['fixed']['mean_grid_mae'][0],.75)
        self.assertAlmostEqual(r['cells'][0]['fixed']['mean_grid_mae'][-1],.5)

    def test_duplicate_target_drift_and_missing_seed_fail_closed(self):
        a=s.CalibrationAccumulator({'U1':0},models=('dlinear',))
        o,y=block(); p={'global':y+1,'full_ft':y,'l2sp':y}
        a.add('dlinear','U1',0,42,o,y,p)
        with self.assertRaises(s.StatisticsError):a.add('dlinear','U1',0,42,o,y,p)
        with self.assertRaises(s.StatisticsError):a.add('dlinear','U1',0,123,o,y+1,p)
        r=a.finalize({0:1})
        self.assertEqual(r['status'],'INCOMPLETE')
        self.assertIsNone(r['cells'][0]['lambda_fixed'])
        self.assertFalse(r['primary_three_seed_eligible'])

    def test_local_n_must_not_be_scoreable_n_or_seed_inconsistent(self):
        a=s.CalibrationAccumulator({'U1':0,'U2':0},models=('dlinear',))
        for seed in s.SEEDS:
            for uid in ('U1','U2'):
                o,y=block();a.add('dlinear',uid,0,seed,o,y,{'global':y+1,'full_ft':y,'l2sp':y})
        r=a.finalize({('dlinear','full_ft',0,42):2,('dlinear','full_ft',0,123):1,
                      ('dlinear','full_ft',0,777):2,('dlinear','l2sp',0):2})
        self.assertEqual(r['cells'][0]['reason'],'LOCAL_TRAIN_N_DIFFERS_ACROSS_SEEDS')
        self.assertEqual(r['cells'][1]['actual_local_train_n'],2)

    def test_structural_global_fallback_is_explicit_n_zero_not_fit(self):
        a=s.CalibrationAccumulator({'U1':0},models=('dlinear',))
        status={m:{'status':'STRUCTURAL_GLOBAL_FALLBACK','reason':'shape'} for m in ('full_ft','l2sp')}
        for seed in s.SEEDS:
            o,y=block();g=y+1
            a.add('dlinear','U1',0,seed,o,y,{'global':g,'full_ft':g,'l2sp':g},status)
        r=a.finalize({0:0})
        self.assertEqual(r['status'],'COMPLETE')
        self.assertEqual(r['structural_fallback_cell_count'],2)
        self.assertEqual(r['cells'][0]['actual_local_train_n'],0)
        self.assertFalse(r['cells'][0]['neural_fit_completed'])
        self.assertEqual(r['cells'][0]['lambda_fixed'],0.)
        out=s.score_customer_block('dlinear','U1',0,42,o,y,{'global':g,'scratch':g,'full_ft':g,'l2sp':g},r,status)
        self.assertEqual(next(x for x in out['customer_seed'] if x['method']=='full_ft_fixed')['status'], 'STRUCTURAL_GLOBAL_FALLBACK')

    def test_structural_fallback_cannot_hide_new_prediction(self):
        a=s.CalibrationAccumulator({'U1':0},models=('dlinear',))
        o,y=block()
        with self.assertRaises(s.StatisticsError):
            a.add('dlinear','U1',0,42,o,y,{'global':y+1,'full_ft':y,'l2sp':y},
                  {'full_ft':'STRUCTURAL_GLOBAL_FALLBACK'})


class EvaluationAggregationTests(unittest.TestCase):
    def test_complete64_rows_with_missing_models_visible(self):
        p=score_all();r=s.summarize(p['customer_seed'],{'U1':0,'U2':0})
        self.assertEqual(len(r['summary']),64)
        d=[x for x in r['summary'] if x['model']=='dlinear']
        self.assertTrue(all(x['status']=='COMPLETE' for x in d))
        n=next(x for x in r['summary'] if x['model']=='nhits' and x['method']=='global')
        self.assertEqual(n['status'],'INCOMPLETE')
        self.assertIsNone(n['mean_customer_mae'])
        self.assertFalse(r['primary_complete'])
        self.assertFalse(r['inferential_tests_performed'])

    def test_metric_average_not_prediction_ensemble(self):
        records=[]
        for seed, error in zip(s.SEEDS,(-1.,1.,0.)):
            o,y=block();pred={m:y+error for m in s.RAW_METHODS}
            records+=s.score_customer_block('dlinear','U1',0,seed,o,y,pred,None)['customer_seed']
        r=s.summarize(records,{'U1':0},models=('dlinear',))
        g=next(x for x in r['summary'] if x['method']=='global')
        self.assertAlmostEqual(g['mean_customer_mae'],2/3)
        self.assertFalse(r['predictions_ensembled_before_metrics'])

    def test_customers_equal_despite_different_window_counts(self):
        records=[]
        for seed in s.SEEDS:
            for uid,days,error in [('U1',1,1.),('U2',3,3.)]:
                o,y=block(days);p={m:y+error for m in s.RAW_METHODS}
                records+=s.score_customer_block('dlinear',uid,0,seed,o,y,p,None)['customer_seed']
        r=s.summarize(records,{'U1':0,'U2':0},models=('dlinear',))
        self.assertEqual(next(x for x in r['summary'] if x['method']=='global')['mean_customer_mae'],2.)

    def test_gain_from_seed_averaged_metrics_not_average_seed_gains(self):
        records=[]
        for seed, ge, ae in zip(s.SEEDS,(1.,100.,1.),(2.,90.,2.)):
            o,y=block();p={'global':y+ge,'scratch':y+ae,'full_ft':y+ae,'l2sp':y+ae}
            records+=s.score_customer_block('dlinear','U1',0,seed,o,y,p,None)['customer_seed']
        r=s.summarize(records,{'U1':0},models=('dlinear',))
        a=next(x for x in r['customer'] if x['method']=='scratch')
        self.assertAlmostEqual(a['gain_pct'],100*(34.-94/3)/34.)
        self.assertGreater(a['gain_pct'],0)

    def test_partial_seeds_do_not_create_three_seed_primary_value(self):
        p=score_all()
        records=[x for x in p['customer_seed'] if not(x['customer']=='U2' and x['seed']==777)]
        r=s.summarize(records,{'U1':0,'U2':0},models=('dlinear',))
        g=next(x for x in r['summary'] if x['method']=='global')
        self.assertEqual(g['status'],'INCOMPLETE')
        self.assertIsNone(g['mean_customer_mae'])
        self.assertEqual(g['complete_customers'],1)
        self.assertEqual(g['diagnostic_available_customer_mean_mae'],1.)
        u=next(x for x in r['customer'] if x['customer']=='U2' and x['method']=='global')
        self.assertEqual(u['seeds_complete'],2)
        self.assertIsNone(u['mae'])

    def test_duplicate_and_key_mismatch_rejected(self):
        p=score_all();r=p['customer_seed']
        with self.assertRaises(s.StatisticsError):s.summarize(r+[r[0]],{'U1':0,'U2':0})
        bad=copy.deepcopy(r);bad[0]['key_target_digest']='wrong'
        with self.assertRaises(s.StatisticsError):s.summarize(bad,{'U1':0,'U2':0})

    def test_zero_global_customer_kept_in_absolute_risk(self):
        records=[]
        for seed in s.SEEDS:
            o,y=block(y=0.);p={'global':y,'scratch':y+1,'full_ft':y+1,'l2sp':y+1}
            records+=s.score_customer_block('dlinear','U1',0,seed,o,y,p,None)['customer_seed']
        r=s.summarize(records,{'U1':0},models=('dlinear',))
        a=next(x for x in r['summary'] if x['method']=='scratch')
        self.assertEqual(a['mean_customer_mae'],1.)
        self.assertEqual(a['gain_defined_customers'],0)
        self.assertEqual(a['global_zero_absolute_harm_count'],1)
        self.assertIsNone(a['negative_transfer_rate'])

    def test_negative_and_severe_boundary_preserved(self):
        records=[]
        for seed in s.SEEDS:
            o,y=block(y=0.);p={'global':y+20,'scratch':y+21,'full_ft':y+20,'l2sp':y+20}
            records+=s.score_customer_block('dlinear','U1',0,seed,o,y,p,None)['customer_seed']
        r=s.summarize(records,{'U1':0},models=('dlinear',))
        a=next(x for x in r['summary'] if x['method']=='scratch')
        self.assertEqual(a['mean_gain_pct'],-5.)
        self.assertEqual(a['negative_transfer_count'],1)
        self.assertEqual(a['severe_negative_transfer_count'],1)

    def test_monthly_explicit_support_and_same_seeds(self):
        p=score_all();r=s.summarize(p['customer_seed'],{'U1':0,'U2':0},models=('dlinear',),
            month_rows=p['monthly'],expected_month_customers={'2020-07':['U1','U2']})
        self.assertEqual(len(r['month_summary']),8)
        self.assertTrue(all(x['expected_support_source']=='frozen_month_customer_keys' for x in r['month_summary']))
        self.assertEqual(next(x for x in r['month_summary'] if x['method']=='global')['mean_customer_mae'],1.)

    def test_wholly_missing_declared_month_is_reported(self):
        r=s.summarize([],{'U1':0},models=('dlinear',),expected_month_customers={'2021-01':['U1']})
        self.assertEqual(len(r['month_summary']),8)
        self.assertTrue(all(x['status']=='INCOMPLETE' for x in r['month_summary']))

    def test_technical_calibration_cannot_be_used_as_final(self):
        cal=basic_calibration(True);o,y=block()
        p={m:y+.5 for m in s.RAW_METHODS}
        r=s.score_customer_block('dlinear','U1',0,42,o,y,p,cal)
        self.assertEqual(next(x for x in r['customer_seed'] if x['method']=='full_ft_fixed')['status'],
                         'TECHNICAL_CALIBRATION_NOT_PRIMARY')
        one=score_all((42,),technical=True)
        out=s.summarize(one['customer_seed'],{'U1':0,'U2':0},expected_seeds=(42,),models=('dlinear',),technical_only=True)
        self.assertTrue(all(x['status']=='TECHNICAL_ONLY' for x in out['summary']))
        self.assertFalse(out['primary_complete'])
        self.assertIsNone(out['summary'][0]['mean_customer_mae'])


class SeasonalTests(unittest.TestCase):
    def test_lag24_and168_are_history_donors(self):
        history=np.arange(504,dtype=float)[None,:];mask=np.ones_like(history,dtype=np.uint8)
        n24=s.seasonal_naive(history,mask,24)
        n168=s.seasonal_naive(history,mask,168)
        np.testing.assert_array_equal(n24['prediction'],history[:,-24:])
        np.testing.assert_array_equal(n168['prediction'],history[:,336:360])
        with self.assertRaises(s.StatisticsError):s.seasonal_naive(history,mask,12)

    def test_missing_donor_preserves_original_neural_support(self):
        o,y=block();history=np.ones((1,504));mask=np.ones_like(history,dtype=np.uint8)
        mask[0,-1]=0;history[0,-1]=np.nan
        naive=s.seasonal_naive(history,mask,24)
        r=s.score_customer_block('dlinear','U1',0,42,o,y,{m:y+1 for m in s.RAW_METHODS},None,
                                seasonal={'seasonal_naive_24h':naive})
        g=next(x for x in r['customer_seed'] if x['method']=='global')
        self.assertEqual(g['target_count'],24)
        self.assertEqual(g['mae'],1.)
        self.assertEqual(r['seasonal'][0]['available_target_count'],23)
        self.assertEqual(r['seasonal'][0]['target_count'],24)
        self.assertEqual(r['seasonal'][0]['status'],'PARTIAL_DONOR_SUPPORT')
        pair=next(x for x in r['paired_seasonal'] if x['method']=='global')
        self.assertEqual(pair['naive_mae_paired'],0.)
        self.assertIsNone(pair['gain_vs_naive_pct'])
        self.assertEqual(pair['neural_mae_paired'],1.)

    def test_all_missing_donors_do_not_make_nan_metrics(self):
        o,y=block();history=np.full((1,504),np.nan);mask=np.zeros((1,504),dtype=np.uint8)
        naive=s.seasonal_naive(history,mask,24)
        r=s.score_customer_block('dlinear','U1',0,42,o,y,{m:y for m in s.RAW_METHODS},None,
                                seasonal={'seasonal_naive_24h':naive})
        self.assertEqual(r['seasonal'][0]['status'],'NO_DONOR_SUPPORT')
        self.assertIsNone(r['seasonal'][0]['mae'])
        json.dumps(r,allow_nan=False)


if __name__ == '__main__': unittest.main(verbosity=2)
