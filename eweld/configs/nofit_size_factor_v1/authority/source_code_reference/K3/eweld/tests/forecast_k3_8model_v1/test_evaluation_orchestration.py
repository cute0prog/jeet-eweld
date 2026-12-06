"""Synthetic files test exact bank loading, fallback, partial matrices and smoke seals."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

import numpy as np


try:
    import jeet_forecast_v1
    CODE = Path(jeet_forecast_v1.__file__).resolve().parent
except ImportError:
    CODE = Path(__file__).resolve().parents[2] / 'code/jeet_forecast_v1'
PACKAGE = '_eweld_evaluation_isolated_fixture'
pkg = types.ModuleType(PACKAGE); pkg.__path__ = [str(CODE)]; sys.modules[PACKAGE] = pkg
common = types.ModuleType(PACKAGE+'.common')


def require(value, message):
    if not value:
        raise RuntimeError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def file_identity(path):
    data=Path(path).read_bytes()
    return {'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}


def dump_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,allow_nan=False),encoding='utf-8')


def safe_relative(root,relative):
    p=(Path(root)/relative).resolve()
    require(p.is_relative_to(Path(root).resolve()),'path escaped root')
    return p


def write_csv(path,rows):
    import csv
    rows=list(rows);fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def array_hash(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a);h.update(str(a.dtype).encode());h.update(json.dumps(list(a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()


for name,value in {'dump_json':dump_json,'elapsed':lambda t:round(time.monotonic()-t,6),'file_identity':file_identity,
                   'fingerprint':fingerprint,'load_json':lambda p:json.loads(Path(p).read_text()),'log':lambda t:None,
                   'require':require,'safe_relative':safe_relative,'write_csv':write_csv,
                   'retry_io':lambda operation:operation(),
                   'sha256_file':lambda p:file_identity(p)['sha256'],'utc_now':lambda:'synthetic',
                   'write_npz':lambda p,**arrays:np.savez_compressed(p,**arrays)}.items():
    setattr(common,name,value)
sys.modules[PACKAGE+'.common']=common
data=types.ModuleType(PACKAGE+'.data');data.array_hash=array_hash;sys.modules[PACKAGE+'.data']=data
E=importlib.import_module(PACKAGE+'.evaluation')


class Prepared:
    def __init__(self,allow_test=False,zero_dev=False):
        self.ids=['U'+str(i) for i in range(1,7)]
        self.clusters={u:(i//2) for i,u in enumerate(self.ids)}
        self.ids_by_cluster={c:[u for u in self.ids if self.clusters[u]==c] for c in range(3)}
        self.allow_test=allow_test;self.zero_dev=zero_dev;self.roles_opened=[]

    def bank(self,ids,role,first_days=None):
        if role=='test' and not self.allow_test:
            raise AssertionError('TEST was opened by a pretest-only function')
        self.roles_opened.append(role)
        return Bank(self,ids,role,first_days)


class Bank:
    def __init__(self,prepared,ids,split,first_days):
        self.ids=list(ids);self.split=split;self.first_days=first_days;self.prepared=prepared
        self.groups={u:np.arange(len(self.customer(u)['origins_ns'])) for u in ids}
        self.n_univariate=sum(map(len,self.groups.values()))
        self.digest=fingerprint({'ids':ids,'role':split,'first_days':first_days,'zero_dev':prepared.zero_dev})
        self.keys_digest=fingerprint({'ids':ids,'role':split,'first_days':first_days})
        self.summary={'split':split,'ids':ids,'windows':self.n_univariate,'customers':len(ids),
                      'actual_participating_customers':sum(bool(len(v)) for v in self.groups.values()),
                      'value_mask_window_digest':self.digest,'keys_digest':self.keys_digest}

    def customer(self,uid):
        n=0 if (self.prepared.zero_dev and uid=='U2' and self.split=='selection') else 2
        dates=['2020-07-01','2020-07-02'] if self.split=='selection' else ['2021-01-01','2021-02-01']
        o=np.array(dates[:n],dtype='datetime64[ns]').astype(np.int64)
        y=np.tile(np.array([0.,-1.,1.]*8),(n,1))
        s24=y+1.;s168=y+2.
        if n:s168[0,0]=np.nan
        return {'origins_ns':o,'y':y,'seasonal_24':s24,'seasonal_168':s168}


def make_jobs(root,prepared,technical=False,models=E.MODELS):
    result={};seeds=(42,) if technical else E.SEEDS;clusters=(0,) if technical else (0,1,2)
    for model in models:
        for seed in seeds:
            for method,cluster in [('global',None)]+[(m,c) for c in clusters for m in ('scratch','full_ft','l2sp')]:
                name=E._job_id(model,seed,method,cluster);ids=prepared.ids if cluster is None else prepared.ids_by_cluster[cluster]
                spec={'model':model,'seed':seed,'method':method,'cluster':cluster,'ids':ids,
                      'technical_only':technical,'fingerprint':fingerprint([name,technical])}
                result[name]={'spec':spec,'summary':{'best_state_sha256':'f'*64,'actual_local_train_customers':len(ids)},
                              'status':'COMPLETE','predictions':{},'job_dir':str(root/'jobs'/name)}
                for role in (('selection',) if technical else ('selection','test')):
                    writer=Prepared(allow_test=True,zero_dev=prepared.zero_dev)
                    bank=writer.bank(ids,role,first_days=7 if technical else None)
                    directory=root/'predictions'/name/role;directory.mkdir(parents=True)
                    files={}
                    for uid in ids:
                        original=bank.customer(uid)
                        if not len(original['origins_ns']):continue
                        error={'global':1.,'scratch':.8,'full_ft':.25,'l2sp':.4}[method]
                        p=directory/(uid+'.npz')
                        np.savez_compressed(p,origins_ns=original['origins_ns'],y=original['y'],
                            prediction=original['y']+error,customer_id=np.array(uid),unit=np.array('kWh'),
                            role=np.array(role),job_fingerprint=np.array(spec['fingerprint']))
                        files[uid]={'relative_path':p.name,**file_identity(p),
                                    'key_target_digest':array_hash(original['origins_ns'].astype('<i8'),original['y'].astype('<f8'))}
                    dump_json(directory/'PREDICTION_BANK.json',{'status':'COMPLETE','job_fingerprint':spec['fingerprint'],
                        'role':role,'input_digest':bank.digest,'ordered_ids':ids,'files':files,'unit':'kWh',
                        'best_state_sha256':'f'*64,'technical_only':technical})
                    result[name]['predictions'][role]=str(directory)
    return result


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_full_primary_matrix_completes_without_ensemble_or_inference_claims(self):
        p=Prepared();jobs=make_jobs(self.root,p)
        cal=E.calibrate_run(p,self.root,jobs)
        report=E.evaluate_run(Prepared(True),self.root,jobs,cal)
        self.assertEqual(len(jobs),240)
        self.assertEqual(cal['status'],'COMPLETE')
        self.assertEqual(report['status'],'COMPLETE')
        self.assertTrue(report['primary_complete'])
        self.assertEqual(len(report['summary']),64)
        self.assertFalse(report['predictions_ensembled_before_metrics'])
        self.assertFalse(report['inferential_tests_performed'])
        self.assertTrue(all(r['expected_customers']==6 and r['complete_customers']==6 for r in report['summary']))
        support=json.loads((self.root/'evaluation/SUPPORT.json').read_text())
        self.assertEqual(len(support['expected_month_customers']),12)
        self.assertEqual(support['expected_month_customers']['2021-12'],[])

    def test_verified_imports_remain_usable_without_new_fit_claim(self):
        p=Prepared();jobs=make_jobs(self.root,p,models=('dlinear',))
        for entry in jobs.values():entry['status']='IMPORTED_VERIFIED'
        cal=E.calibrate_run(p,self.root,jobs)
        self.assertTrue(all(c['status']=='COMPLETE' for c in cal['cells'] if c['model']=='dlinear'))
        report=E.evaluate_run(Prepared(True),self.root,jobs,cal)
        self.assertTrue(all(r['status']=='COMPLETE' for r in report['summary'] if r['model']=='dlinear'))
        self.assertFalse(report['neural_fit_performed_by_evaluation'])

    def test_technical_pipeline_all_models_first7days_no_test_and_no_primary_claim(self):
        p=Prepared();jobs=make_jobs(self.root,p,technical=True)
        cal=E.calibrate_run(p,self.root,jobs,technical_only=True,expected_seeds=(42,),cluster_subset=(0,))
        report=E.evaluate_development_smoke(p,self.root,jobs,cal)
        self.assertEqual(cal['status'],'COMPLETE');self.assertEqual(report['status'],'COMPLETE')
        self.assertTrue(report['technical_only']);self.assertFalse(report['primary_complete'])
        self.assertEqual(len(report['summary']),64)
        self.assertTrue(all(r['status']=='TECHNICAL_ONLY' and not r['primary_three_seed_eligible'] for r in report['summary']))
        self.assertNotIn('test',p.roles_opened)
        self.assertTrue((self.root/'evaluation/SUMMARY_64.csv').is_file())
        self.assertTrue((self.root/'evaluation/METRICS.json').is_file())
        self.assertIsNone(report['summary'][0]['mean_customer_mae'])

    def test_partial_primary_keeps_64_rows_and_all_expected_customers_seeds(self):
        p=Prepared();jobs=make_jobs(self.root,p,models=('dlinear',))
        cal=E.calibrate_run(p,self.root,jobs)
        test=Prepared(allow_test=True)
        report=E.evaluate_run(test,self.root,jobs,cal)
        self.assertEqual(cal['status'],'PARTIAL');self.assertEqual(report['status'],'PARTIAL')
        self.assertEqual(len(report['summary']),64)
        rows=[r for r in report['summary'] if r['model']=='dlinear']
        self.assertTrue(all(r['status']=='COMPLETE' and r['expected_customers']==6 for r in rows))
        self.assertTrue(all(r['status']=='INCOMPLETE' for r in report['summary'] if r['model']!='dlinear'))
        self.assertEqual(report['expected_seeds'],[42,123,777])
        self.assertEqual(rows[0]['mean_customer_mae'],1.)

    def test_corrupt_prediction_preserves_support_marks_failure_not_fallback(self):
        p=Prepared();jobs=make_jobs(self.root,p,models=('dlinear',))
        cal=E.calibrate_run(p,self.root,jobs)
        name='dlinear_seed123_scratch_c0'
        path=Path(jobs[name]['predictions']['test'])/'U1.npz';path.write_bytes(b'corrupt')
        report=E.evaluate_run(Prepared(True),self.root,jobs,cal)
        row=next(r for r in report['summary'] if r['model']=='dlinear' and r['method']=='scratch')
        self.assertEqual(row['status'],'INCOMPLETE');self.assertEqual(row['expected_customers'],6)
        self.assertEqual(row['missing_or_failed_customers'],1);self.assertIsNone(row['mean_customer_mae'])
        self.assertEqual(row['structural_fallback_customers'],0)
        support=json.loads((self.root/'evaluation/SUPPORT.json').read_text())
        self.assertEqual(support['prediction_failures'][0]['customer'],'U1')

    def test_inner_npz_role_mismatch_rejected_even_with_updated_valid_checksum(self):
        p=Prepared();jobs=make_jobs(self.root,p,models=('dlinear',))
        name='dlinear_seed42_full_ft_c0';directory=Path(jobs[name]['predictions']['selection'])
        path=directory/'U1.npz'
        with np.load(path,allow_pickle=False) as values:arrays={k:values[k].copy() for k in values.files}
        arrays['role']=np.array('test');np.savez_compressed(path,**arrays)
        manifest=json.loads((directory/'PREDICTION_BANK.json').read_text())
        manifest['files']['U1'].update(file_identity(path));dump_json(directory/'PREDICTION_BANK.json',manifest)
        cal=E.calibrate_run(p,self.root,jobs)
        failures=cal['prediction_failures']
        self.assertEqual(len(failures),1)
        self.assertIn('role',failures[0]['reason'])
        cell=next(c for c in cal['cells'] if c['model']=='dlinear' and c['method']=='full_ft' and c['cluster']==0)
        self.assertEqual(cell['status'],'INCOMPLETE')

    def test_structural_fallback_zero_dev_member_keeps_global_and_no_local_fit_claim(self):
        p=Prepared(zero_dev=True);jobs=make_jobs(self.root,p,technical=True)
        for model in E.MODELS:
            for method in ('full_ft','l2sp'):
                name=E._job_id(model,42,method,0)
                jobs[name].update(status='STRUCTURAL_GLOBAL_FALLBACK',summary={'actual_local_train_customers':0},
                                  virtual_global_job_id=E._job_id(model,42,'global'))
        cal=E.calibrate_run(p,self.root,jobs,technical_only=True,expected_seeds=(42,),cluster_subset=(0,))
        self.assertEqual(cal['status'],'COMPLETE')
        self.assertTrue(all(c['status']=='STRUCTURAL_GLOBAL_FALLBACK' and c['actual_local_train_n']==0 for c in cal['cells']))
        report=E.evaluate_development_smoke(p,self.root,jobs,cal)
        self.assertEqual(report['status'],'COMPLETE')
        self.assertEqual(report['original_quality_customer_n'],1)
        self.assertFalse(report['primary_complete'])

    def test_changed_calibration_best_state_invalidates_coefficients_without_reselecting(self):
        p=Prepared();jobs=make_jobs(self.root,p,models=('dlinear',))
        cal=E.calibrate_run(p,self.root,jobs)
        jobs['dlinear_seed42_full_ft_c0']['summary']['best_state_sha256']='a'*64
        report=E.evaluate_run(Prepared(True),self.root,jobs,cal)
        self.assertIn('dlinear_seed42_full_ft_c0',report['calibration_lineage_mismatches'])
        fixed=next(r for r in report['summary'] if r['model']=='dlinear' and r['method']=='full_ft_fixed')
        self.assertEqual(fixed['status'],'INCOMPLETE')
        self.assertIsNone(fixed['mean_customer_mae'])

    def test_changed_actual_train_n_invalidates_hierarchical_coefficient_lineage(self):
        p=Prepared();jobs=make_jobs(self.root,p,models=('dlinear',))
        cal=E.calibrate_run(p,self.root,jobs)
        jobs['dlinear_seed42_full_ft_c0']['summary']['actual_local_train_customers']=1
        report=E.evaluate_run(Prepared(True),self.root,jobs,cal)
        self.assertIn('dlinear_seed42_full_ft_c0',report['calibration_lineage_mismatches'])
        hierarchy=next(r for r in report['summary'] if r['model']=='dlinear' and r['method']=='full_ft_hierarchical')
        self.assertEqual(hierarchy['status'],'INCOMPLETE')

    def test_technical_coefficients_cannot_satisfy_final_evaluation(self):
        p=Prepared();jobs=make_jobs(self.root,p,technical=True)
        cal=E.calibrate_run(p,self.root,jobs,technical_only=True,expected_seeds=(42,),cluster_subset=(0,))
        with self.assertRaises(RuntimeError):
            E.evaluate_run(Prepared(True),self.root,jobs,cal)

    def test_missing_plan_spec_is_explicit_partial_not_exception(self):
        p=Prepared();jobs={E._job_id('dlinear',42,'global'):{'model':'dlinear','seed':42,'method':'global',
              'cluster':None,'status':'MISSING','spec':None,'summary':None,'predictions':{}}}
        cal=E.calibrate_run(p,self.root,jobs)
        self.assertEqual(cal['status'],'PARTIAL')
        self.assertEqual(len(cal['cells']),48)
        self.assertTrue(all(c['status']=='INCOMPLETE' for c in cal['cells']))
        self.assertNotIn('test',p.roles_opened)


if __name__=='__main__':
    unittest.main()
