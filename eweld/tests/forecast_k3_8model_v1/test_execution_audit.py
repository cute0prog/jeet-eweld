"""Execution audit fixtures: metadata and tiny bytes, never actual model fitting."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

try:
    import jeet_forecast_v1
    CODE=Path(jeet_forecast_v1.__file__).resolve().parent
except ImportError:
    CODE=Path(__file__).resolve().parents[2]/'code/jeet_forecast_v1'
PACKAGE='_eweld_execution_audit_fixture'
pkg=types.ModuleType(PACKAGE);pkg.__path__=[str(CODE)];sys.modules[PACKAGE]=pkg
P=importlib.import_module(PACKAGE+'.protocol')
common=types.ModuleType(PACKAGE+'.common')


def file_identity(path):
    data=Path(path).read_bytes()
    return {'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}


def dump_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')


def safe_relative(root,relative):
    path=(Path(root)/relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):raise ValueError('relative file escaped root')
    return path


for name,value in {'MODELS':P.MODELS,'SEEDS':P.SEEDS,'OUTPUTS':P.OUTPUTS,'dump_json':dump_json,
                   'file_identity':file_identity,'fingerprint':P.canonical_digest,
                   'load_json':lambda p:json.loads(Path(p).read_text()),'safe_relative':safe_relative,
                   'utc_now':lambda:'synthetic_fixture_not_native_run'}.items():
    setattr(common,name,value)
sys.modules[PACKAGE+'.common']=common
A=importlib.import_module(PACKAGE+'.audit')


class ExecutionAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.source='a'*64
        self.contract={'status':'FROZEN_BEFORE_TEST','created_before_this_run_test_values_opened':True,
            'settings':P.default_settings(),'ordered_ids':['U'+str(i) for i in range(1,157)],
            'source':{'fingerprint':self.source},'execution_fingerprint':'b'*64,
            'test_was_previously_observed_in_B3':True,'fresh_confirmatory_holdout_claim':False}
        self.jobs={}
        for row in P.job_plan(self.contract['settings']):
            name=row['job_id'];directory=self.root/'jobs'/name;directory.mkdir(parents=True)
            # These are deliberately non-model synthetic bytes. The audit checks
            # identities of already verified states, not checkpoint deserialization.
            (directory/'best_state.pt').write_bytes(('synthetic evidence '+name).encode())
            fp=P.canonical_digest({'synthetic_job':name})
            spec={k:row[k] for k in ('model','seed','method','cluster','max_steps')}
            spec.update(fingerprint=fp,technical_only=False)
            summary={'status':'COMPLETE','fingerprint':fp,'technical_only':False,
                     'best_state_sha256':file_identity(directory/'best_state.pt')['sha256'],
                     'best_state_restored':True,'best_step':200,'end_step':row['max_steps'],
                     'stop_reason':'max_steps','best_monitor_loss':.5,
                     'actual_local_train_customers':row['planned_fixed_members'],
                     'resumed_from_full_checkpoint':False}
            self.jobs[name]={**row,'spec':spec,'summary':summary,'status':'COMPLETE','job_dir':str(directory)}
        cells=[]
        for model in P.MODELS:
            for method in ('full_ft','l2sp'):
                for cluster,n in enumerate((66,48,42)):
                    cells.append({'model':model,'method':method,'cluster':cluster,'status':'COMPLETE',
                        'expected_seeds':list(P.SEEDS),'completed_seed_count':3,'technical_only':False,
                        'actual_local_train_n':n,'lambda_fixed':.5,'lambda_hierarchical':.2})
        self.calibration={'status':'COMPLETE','expected_seeds':list(P.SEEDS),'technical_only':False,
            'primary_three_seed_eligible':True,'cells':cells,'prediction_failures':[],
            'coefficient_fingerprint':'c'*64}
        rows=[{'model':m,'method':o,'status':'COMPLETE','primary_three_seed_eligible':True,
               'expected_customers':153,'complete_customers':153,'mean_customer_mae':.5,
               'mean_customer_rmse':.75,'mean_customer_smape':12.5} for m in P.MODELS for o in P.OUTPUTS]
        ev=self.root/'evaluation';ev.mkdir()
        (ev/'SUMMARY_64.csv').write_text('synthetic rows only\n')
        dump_json(ev/'SUPPORT.json',{'synthetic_fixture':True})
        self.metrics={'status':'COMPLETE','primary_complete':True,'summary':rows,'role':'test',
            'technical_only':False,'expected_seeds':list(P.SEEDS),'calibration_lineage_mismatches':{},
            'prediction_failures_this_call':[],'calibration_fingerprint':'c'*64,'evaluation_fingerprint':'d'*64,
            'files':{'SUMMARY_64.csv':{'rows':64,**file_identity(ev/'SUMMARY_64.csv')},
                     'SUPPORT.json':file_identity(ev/'SUPPORT.json')},
            'predictions_ensembled_before_metrics':False,'inferential_tests_performed':False,
            'test_status':'POST_HOC_EXTERNAL_EXTENSION_2021_ALREADY_OBSERVED_B3'}
        for name in ('DATA_ACCESS_AUDIT_TRAIN_DEV.json','DATA_ACCESS_AUDIT_CALIBRATION.json'):
            dump_json(self.root/name,{'test_value_access_allowed':False,
                                    'access_log':[{'relative_path':'hourly_pretest/U1.npz'}]})

    def tearDown(self):
        self.temp.cleanup()

    def audit(self,source=None):
        return A.write_execution_audit(self.root,self.contract,self.jobs,self.calibration,self.metrics,
                                       source_fingerprint=source or self.source)

    def check_state(self,result,name):
        return next(r['status'] for r in result['checks'] if r['check']==name)

    def test_full240_and64_actual_schema_including_csv_row_metadata_passes(self):
        result=self.audit()
        self.assertEqual(result['status'],'PASS',result['checks'])
        self.assertEqual(result['completed_neural_fits'],240)
        self.assertEqual(result['structural_global_fallback_count'],0)
        self.assertTrue(result['test_2021_previously_observed_in_B3'])
        self.assertTrue(result['new_experiment_is_post_hoc_external_extension'])
        self.assertFalse(result['all_raw_cache_889_reaudit_claimed'])
        self.assertIn('not independent scientific replication',result['scope'])

    def test_structural_fallback_counts_three_paths_but_zero_new_local_fits(self):
        for seed in P.SEEDS:
            name=f'dlinear_seed{seed}_full_ft_c0';entry=self.jobs[name]
            parent=f'dlinear_seed{seed}_global_all'
            entry['status']='STRUCTURAL_GLOBAL_FALLBACK'
            entry['virtual_global_job_id']=parent
            entry['spec']['anchor_state_sha256']=self.jobs[parent]['summary']['best_state_sha256']
            entry['summary'].update(status='STRUCTURAL_GLOBAL_FALLBACK',neural_fit_completed=False,
                                    actual_local_train_customers=0)
        cell=next(c for c in self.calibration['cells'] if c['model']=='dlinear' and c['method']=='full_ft' and c['cluster']==0)
        cell.update(status='STRUCTURAL_GLOBAL_FALLBACK',neural_fit_completed=False,actual_local_train_n=0,
                    lambda_fixed=0.,lambda_hierarchical=0.)
        result=self.audit()
        self.assertEqual(result['status'],'PASS',result['checks'])
        self.assertEqual(result['completed_neural_fits'],237)
        self.assertEqual(result['structural_global_fallback_count'],3)

    def test_missing_seed_paths_are_incomplete(self):
        self.jobs={k:v for k,v in self.jobs.items() if v['seed']!=777}
        result=self.audit()
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(self.check_state(result,'complete_240_path_matrix'),'INCOMPLETE_OR_FAIL')

    def test_missing_single_path_and_partial64_rows_do_not_pass(self):
        del self.jobs['nhits_seed777_scratch_c2']
        self.metrics.update(status='PARTIAL',primary_complete=False)
        row=next(r for r in self.metrics['summary'] if r['model']=='nhits' and r['method']=='scratch')
        row.update(status='INCOMPLETE',primary_three_seed_eligible=False,complete_customers=112,mean_customer_mae=None)
        result=self.audit()
        self.assertEqual(len(self.metrics['summary']),64)
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(self.check_state(result,'all_primary_rows_complete'),'INCOMPLETE_OR_FAIL')

    def test_changed_best_state_hash_rejected(self):
        p=Path(self.jobs['dlinear_seed42_global_all']['job_dir'])/'best_state.pt';p.write_bytes(b'changed')
        result=self.audit()
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(self.check_state(result,'all_fit_or_structural_paths_accounted_for'),'INCOMPLETE_OR_FAIL')

    def test_changed_source_rejected(self):
        result=self.audit(source='f'*64)
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(self.check_state(result,'current_source_equals_frozen'),'INCOMPLETE_OR_FAIL')

    def test_pretest_TEST_payload_access_rejected_for_windows_separators(self):
        dump_json(self.root/'DATA_ACCESS_AUDIT_TRAIN_DEV.json',{'test_value_access_allowed':False,
            'access_log':[{'relative_path':'hourly_test2021\\U1.npz'}]})
        result=self.audit()
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(self.check_state(result,'pretest_commands_did_not_consume_TEST_payloads'),'INCOMPLETE_OR_FAIL')

    def test_changed_table_bytes_rejected(self):
        (self.root/'evaluation/SUMMARY_64.csv').write_text('changed\n')
        result=self.audit()
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(self.check_state(result,'evaluation_table_and_support_hashes'),'INCOMPLETE_OR_FAIL')

    def test_one_seed_or_duplicate_calibration_cells_not_three_seed_complete(self):
        self.calibration['expected_seeds']=[42]
        result=self.audit()
        self.assertEqual(self.check_state(result,'three_seed_DEV_calibration'),'INCOMPLETE_OR_FAIL')
        self.calibration['expected_seeds']=list(P.SEEDS)
        self.calibration['cells'][-1]=copy.deepcopy(self.calibration['cells'][0])
        result=self.audit()
        self.assertEqual(self.check_state(result,'three_seed_DEV_calibration'),'INCOMPLETE_OR_FAIL')

    def test_label_COMPLETE_cannot_hide_missing_primary_metric(self):
        self.metrics['summary'][0]['mean_customer_mae']=None
        result=self.audit()
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(self.check_state(result,'all_primary_rows_complete'),'INCOMPLETE_OR_FAIL')

    def test_false_fresh_holdout_claim_rejected(self):
        self.contract['fresh_confirmatory_holdout_claim']=True
        result=self.audit()
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(self.check_state(result,'post_hoc_scope_preserved'),'INCOMPLETE_OR_FAIL')

    def test_weight_only_or_unqualified_resume_not_counted_complete(self):
        self.jobs['dlinear_seed42_scratch_c0']['summary'].update(resumed_from_full_checkpoint=True,resume_audit={})
        result=self.audit()
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(result['completed_neural_fits'],239)


if __name__=='__main__':
    unittest.main()
