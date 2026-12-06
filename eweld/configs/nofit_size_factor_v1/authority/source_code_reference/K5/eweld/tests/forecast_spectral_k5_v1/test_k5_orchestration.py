"""Synthetic stage/lineage safeguards; no user data or actual model execution."""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from jeet_forecast_k5_v1 import coordinator as mod
from jeet_forecast_k5_v1.common import dump_json


def complete_model(model='dlinear'):
    entries={}
    for s in mod.SEEDS:
        for method,cluster in [('global',None)]+[(m,c) for m in ('scratch','full_ft','l2sp') for c in range(5)]:
            name=mod.job_id(model,s,method,cluster)
            entries[name]={'job_id':name,'model':model,'seed':s,'method':method,
                           'cluster':cluster,'status':'IMPORTED_VERIFIED' if method=='global' else 'COMPLETE'}
    cells=[{'model':model,'method':m,'cluster':c,'status':'COMPLETE','expected_seeds':list(mod.SEEDS)}
           for m in ('full_ft','l2sp') for c in range(5)]
    return entries,{'expected_seeds':list(mod.SEEDS),'technical_only':False,'cells':cells}


class TestGate(unittest.TestCase):
    def test_complete_48_by_10_releases_only_that_model(self):
        e,c=complete_model();ready,fail=mod.test_release_eligibility(e,c)
        self.assertEqual(ready,['dlinear']);self.assertNotIn('dlinear',fail)

    def test_missing_c4_cannot_open_test(self):
        e,c=complete_model();e.pop(mod.job_id('dlinear',777,'l2sp',4))
        self.assertEqual(mod.test_release_eligibility(e,c)[0],[])

    def test_same_count_duplicate_calibration_does_not_open_test(self):
        e,c=complete_model();c['cells'][-1]=copy.deepcopy(c['cells'][0])
        self.assertEqual(mod.test_release_eligibility(e,c)[0],[])

    def test_one_seed_smoke_never_production_gate(self):
        e,c=complete_model();c.update(expected_seeds=[42],technical_only=True)
        self.assertEqual(mod.test_release_eligibility(e,c)[0],[])

    def test_one_failed_dependency_blocks_only_affected_model(self):
        e,c=complete_model();e2,c2=complete_model('tide');e.update(e2);c['cells'].extend(c2['cells'])
        e[mod.job_id('dlinear',42,'global',None)]['status']='FAILED_INTEGRITY'
        self.assertEqual(mod.test_release_eligibility(e,c)[0],['tide'])

    def test_structural_fallback_can_be_explicit_without_new_fit(self):
        e,c=complete_model();e[mod.job_id('dlinear',777,'l2sp',4)]['status']='STRUCTURAL_GLOBAL_FALLBACK'
        self.assertEqual(mod.test_release_eligibility(e,c)[0],['dlinear'])


class TestStoredCompletion(unittest.TestCase):
    def test_external_local_reuse_cannot_silently_replace_new_K5_fits(self):
        with self.assertRaisesRegex(mod.ForecastError,'pinned accepted K3 Global24'):
            mod.Coordinator(Path('unused'),reuse_root='old_local_results')

    def setup_job(self,root,method,technical=True,bad=False,reuse=False):
        name=mod.job_id('dlinear',42,method,None if method=='global' else 0)
        p=root/'jobs'/name;p.mkdir(parents=True)
        spec={'job_id':name,'fingerprint':'fp_'+method,'method':method}
        dump_json(p/'FORECAST_JOB.json',spec)
        data=(method+'_state').encode();(p/'best_state.pt').write_bytes(data)
        dump_json(p/'training_summary.json',{'fingerprint':spec['fingerprint'],'status':'COMPLETE',
            'technical_only':technical,'best_state_sha256':'bad' if bad else hashlib.sha256(data).hexdigest()})
        if reuse:dump_json(p/'REUSE_AUDIT.json',{'status':'IMPORTED_VERIFIED'})
        return {'job_id':name,'model':'dlinear','seed':42,'method':method,'cluster':None if method=='global' else 0}

    def test_corrupt_state_preserves_other_completed_state(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);rows=[self.setup_job(p,'global',bad=True),self.setup_job(p,'scratch')]
            c=mod.Coordinator.__new__(mod.Coordinator);c.technical=p;c.run_dir=None;c.settings={};c.base_settings={}
            with patch.object(mod,'job_plan',return_value=rows):e=c.entries(technical=True)
            self.assertEqual(e[rows[0]['job_id']]['status'],'FAILED_INTEGRITY')
            self.assertEqual(e[rows[1]['job_id']]['status'],'COMPLETE')
            self.assertTrue((p/'jobs'/rows[0]['job_id']/'best_state.pt').is_file())

    def test_production_global_without_dependency_proof_is_not_complete(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);rows=[self.setup_job(p,'global',technical=False)]
            c=mod.Coordinator.__new__(mod.Coordinator);c.run_dir=p;c.technical=p;c.settings={};c.base_settings={}
            with patch.object(mod,'job_plan',return_value=rows):e=c.entries()
            self.assertEqual(e[rows[0]['job_id']]['status'],'FAILED_INTEGRITY')

    def test_failed_global_import_never_starts_production_global_fit(self):
        from jeet_forecast_k5_v1 import global_reuse, reporting
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);name=mod.job_id('dlinear',42,'global',None)
            e={name:{'job_id':name,'model':'dlinear','seed':42,'method':'global','cluster':None,
                     'status':'MISSING','spec':None,'summary':None,'job_dir':str(p/'jobs'/name),'predictions':{}}}
            c=mod.Coordinator.__new__(mod.Coordinator);c.run_dir=p;c.technical=p;c.settings={};c.reuse=None
            c.prepared=Mock();c.prepared.audit.return_value={};c.resolved=Mock();c.entries=Mock(return_value=e)
            c.record_register=Mock();c.ensure_spec=Mock();c.prediction=Mock()
            with (patch.object(global_reuse,'import_global_dependency',side_effect=RuntimeError('bad binary')),
                  patch.object(mod,'worker_call') as worker,
                  patch.object(reporting,'budget_report')):
                _,report=c.train_paths(models=('dlinear',),seeds=(42,))
            self.assertEqual(report['status'],'PARTIAL');worker.assert_not_called()
            c.ensure_spec.assert_not_called();c.prediction.assert_not_called()
            self.assertTrue((p/'jobs'/name/'FAILURE.json').is_file())


if __name__=='__main__':unittest.main()
