"""Small semantic fixtures for no-fit sMAPE/MAE contributions.

These tests use synthetic arrays and do not open an EWELD workspace, import a
forecast package, train, infer, install packages or query GPU processes.
"""
from pathlib import Path
import importlib.util
import math
import sys
import unittest

import numpy as np

MODULE=Path(__file__).resolve().parents[1]/'code/jeet_diagnostic_v1/compute.py'
spec=importlib.util.spec_from_file_location('jeet_nofit_fixture_compute',MODULE)
c=importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def block(y,p,customer='U1',seed=42,threshold=1.,model='dlinear',method='global',chunk=2):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    a=c.ContributionAccumulator(threshold,y.size)
    for i in range(0,y.size,chunk):a.update(y.reshape(-1)[i:i+chunk],p.reshape(-1)[i:i+chunk])
    return a.finalize({'model':model,'method':method,'customer':customer,'cluster':0,'seed':seed,'key_target_digest':'fixed-'+customer})


class NoFitContributionTests(unittest.TestCase):
    def test_training_threshold_uses_released_strictly_positive_only(self):
        r=c.train_positive_p10([0,-5,1,2,11,999,np.nan],[1,1,1,1,1,0,0])
        self.assertAlmostEqual(r['threshold'],1.2)
        self.assertEqual(r['train_positive_hour_count'],3)
        self.assertFalse(r['test_values_used_for_threshold'])
        self.assertEqual(r['quantile_method'],'linear')
        with self.assertRaises(c.DiagnosticMathError):c.train_positive_p10([1,np.nan],[1,1])
        with self.assertRaises(c.DiagnosticMathError):c.train_positive_p10([1,2],[1,2])

    def test_exact_zero_negative_threshold_boundary_and_nearzero(self):
        tiny=np.nextafter(0.,1.)
        y=np.array([-1.,-0.,0.,tiny,1.,np.nextafter(1.,2.)])
        self.assertEqual(c.target_bin_indices(y,1.).tolist(),[1,0,0,2,2,3])
        self.assertEqual(c.prediction_sign_indices([-tiny,-0.,0.,tiny]).tolist(),[0,1,1,2])

    def test_null_train_threshold_marks_small_na_and_retains_positive_targets(self):
        threshold=c.train_positive_p10([0,-1,999],[1,1,0])
        self.assertIsNone(threshold['threshold'])
        r=block([0,-1,2,3],[1,-2,2,4],threshold=threshold)
        small=[b for b in r['bins'] if b['target_bin']=='SMALL_POSITIVE']
        self.assertTrue(all(b['bin_status']=='N_A_NO_TRAIN_POSITIVE_THRESHOLD' for b in small))
        self.assertTrue(all(b['within_bin_mae'] is None and b['mae_contribution']==0 for b in small))
        self.assertEqual(sum(b['bin_count'] for b in r['bins'] if b['target_bin']=='OTHER_POSITIVE'),2)
        self.assertEqual(sum(b['bin_count'] for b in r['bins']),4)

    def test_zero_smape_and_opposite_signs_match_frozen_definition(self):
        r=block([0,0,1,-1,2],[0,1,-1,1,2])
        self.assertAlmostEqual(r['metrics']['smape'],120.)
        self.assertAlmostEqual(r['metrics']['mae'],1.)
        z=next(b for b in r['bins'] if (b['target_bin'],b['prediction_sign'])==('ZERO','ZERO'))
        self.assertEqual(z['within_bin_smape'],0.)
        self.assertEqual(sum(b['smape_contribution'] for b in r['bins']),r['metrics']['smape'])

    def test_chunking_is_invariant_and_contributions_recover_metrics(self):
        y=np.array([-3.,0.,0.,.01,.5,1.,10.,100.])
        p=np.array([2.,0.,-1.,.02,-.25,2.,11.,90.])
        a=block(y,p,chunk=1);b=block(y,p,chunk=8)
        for metric in ['mae','mse','rmse','smape']:self.assertAlmostEqual(a['metrics'][metric],b['metrics'][metric],places=12)
        for metric in ['mae','mse','smape']:
            self.assertAlmostEqual(sum(r[metric+'_contribution'] for r in a['bins']),a['metrics'][metric],places=12)
        self.assertAlmostEqual(sum(r['target_fraction'] for r in a['bins']),1.)
        self.assertAlmostEqual(math.sqrt(sum(r['mse_contribution'] for r in a['bins'])),a['metrics']['rmse'])

    def test_unequal_customer_target_counts_use_original_customer_weighting(self):
        pop=c.PopulationAccumulator(['U1','U2'])
        for seed,p1,p2 in [(42,2.,0.),(123,4.,0.),(777,6.,0.)]:
            pop.add_seed(block([0],[p1],customer='U1',seed=seed))
            pop.add_seed(block(np.ones(9),np.full(9,p2),customer='U2',seed=seed))
        r=pop.finalize();m=r['metrics'][0]
        # U1 MAE=(2+4+6)/3=4, U2 MAE=1; equal customers =>2.5.
        self.assertAlmostEqual(m['mean_customer_mae'],2.5)
        self.assertNotAlmostEqual(m['mean_customer_mae'],(4+9)/10)
        self.assertAlmostEqual(sum(b['mae_contribution'] for b in r['bins']),2.5)
        zero_pos=next(b for b in r['bins'] if (b['target_bin'],b['prediction_sign'])==('ZERO','POSITIVE'))
        self.assertAlmostEqual(zero_pos['mae_contribution'],2.)
        self.assertAlmostEqual(zero_pos['smape_contribution'],100.)
        self.assertEqual(zero_pos['within_bin_mae'],4.)
        self.assertEqual(zero_pos['within_bin_smape'],200.)

    def test_seed_metric_average_not_prediction_ensemble(self):
        results=[block([0,0],[p,p],seed=s) for s,p in [(42,-1.),(123,0.),(777,1.)]]
        r=c.aggregate_seed_results(results)
        self.assertAlmostEqual(r['metrics']['mae'],2/3)
        self.assertAlmostEqual(r['metrics']['smape'],400/3)
        # Averaging the predictions first would wrongly give0.
        self.assertGreater(r['metrics']['mae'],0)

    def test_mean_rmse_is_not_root_population_mse_or_sum_of_bin_rmse(self):
        pop=c.PopulationAccumulator(['U1','U2'])
        for seed in c.SEEDS:
            pop.add_seed(block([0,0],[0,0],customer='U1',seed=seed))
            pop.add_seed(block([0,0],[4,4],customer='U2',seed=seed))
        r=pop.finalize();m=r['metrics'][0]
        self.assertEqual(m['mean_customer_rmse'],2.)
        self.assertEqual(m['mean_customer_mse'],8.)
        self.assertNotEqual(m['mean_customer_rmse'],math.sqrt(m['mean_customer_mse']))

    def test_missing_duplicate_customer_or_seed_cannot_reduce_support(self):
        p=c.PopulationAccumulator(['U1','U2'])
        for seed in c.SEEDS:p.add_seed(block([1],[2],seed=seed))
        with self.assertRaises(c.DiagnosticMathError):p.finalize()
        with self.assertRaises(c.DiagnosticMathError):p.add_seed(block([1],[2],seed=42))
        p=c.PopulationAccumulator(['U1'])
        p.add_seed(block([1],[2],seed=42))
        with self.assertRaises(c.DiagnosticMathError):p.finalize()
        with self.assertRaises(c.DiagnosticMathError):p.add_seed(block([1],[2],seed=42))
        with self.assertRaises(c.DiagnosticMathError):p.add_seed(block([1],[2],seed=999))

    def test_nonfinite_shape_partial_and_overflow_rejected(self):
        a=c.ContributionAccumulator(1.,2)
        with self.assertRaises(c.DiagnosticMathError):a.update([1,2],[1])
        with self.assertRaises(c.DiagnosticMathError):a.update([1,np.nan],[1,2])
        with self.assertRaises(c.DiagnosticMathError):a.update([1,2],[1,np.inf])
        a.update([1],[1])
        with self.assertRaises(c.DiagnosticMathError):a.finalize(dict(model='d',method='g',customer='U1',seed=42))
        with self.assertRaises(c.DiagnosticMathError):a.update([1,2],[1,2])
        a=c.ContributionAccumulator(1.,1)
        with self.assertRaises(c.DiagnosticMathError):a.update([1e308],[-1e308])

    def test_target_facts_distinguish_naive_perfect_nonconstant_and_constant(self):
        f=c.TargetFactsAccumulator('U89');f.update([0,0],[0,0]);r=f.finalize()
        self.assertEqual(r['target_characterization'],'ALL_ZERO')
        self.assertEqual(r['constant_target_value'],0.)
        f=c.TargetFactsAccumulator('U117');f.update([3,3],[3,3]);r=f.finalize()
        self.assertEqual(r['target_characterization'],'CONSTANT_NONZERO')
        f=c.TargetFactsAccumulator('U121');f.update([1,2,1,2],[1,2,1,2]);r=f.finalize()
        self.assertTrue(r['naive24_exactly_matches_all_targets'])
        self.assertEqual(r['naive24_mae'],0.)
        self.assertEqual(r['target_characterization'],'VARYING')
        self.assertIsNone(r['constant_target_value'])
        self.assertEqual(r['cause_of_values'],'NOT_INFERRED')
        f=c.TargetFactsAccumulator('U209');f.update([-1,0,1],[-1,0,1]);r=f.finalize()
        self.assertTrue(r['contains_negative_and_positive'])

    def test_rows_convenience_matches_streaming_population_and_multiple_outputs(self):
        all_rows=[];pop=c.PopulationAccumulator(['U1'])
        for method in ['global','seasonal_naive_24h','seasonal_naive_168h']:
            for seed in c.SEEDS:
                r=block([0,1,-1],[0,2,-1],seed=seed,method=method)
                pop.add_seed(r);all_rows.extend(r['bins'])
        a=pop.finalize();b=c.aggregate_contributions(all_rows,['U1'])
        self.assertEqual(len(b['metrics']),3)
        for x,y in zip(a['metrics'],b['metrics']):
            self.assertEqual(x['method'],y['method'])
            for name in ['mae','mse','rmse','smape']:self.assertAlmostEqual(x['mean_customer_'+name],y['mean_customer_'+name])
        self.assertEqual(a['bins'],b['bins'])


if __name__=='__main__':unittest.main(verbosity=2)
