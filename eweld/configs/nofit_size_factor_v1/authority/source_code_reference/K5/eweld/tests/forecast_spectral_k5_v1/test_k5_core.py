"""K5 fixed membership, dependency identity and transaction corruption fixtures.

These tests do not fit a model, open EWELD arrays, or claim native GPU validation.
The dependency transaction fixture stubs only native construction and installed
original-source availability, while actual metadata/checkpoint byte checks run.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PureWindowsPath
import tempfile
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jeet_forecast_k5_v1 import global_reuse as reuse
from jeet_forecast_k5_v1.common import MODULE_DIR, ForecastError, config_dir, file_identity
from jeet_forecast_k5_v1.data import (K5_ASSIGNMENT_DIGEST, K5_MEMBERSHIP_SHA256,
    K5_SIZES, K5_TRAIN_WINDOWS, parse_k5_membership)
from jeet_forecast_k5_v1.protocol import (MODELS, SEEDS, ProtocolError, canonical_digest,
    default_settings, job_plan, make_job_spec, validate_settings)


ROOT=Path(__file__).resolve().parents[3]
CONFIG=config_dir(ROOT)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


class K5ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract=read(CONFIG/'reference/K3_EXECUTION_CONTRACT_AS_RECEIVED.json')
        cls.membership=(CONFIG/'STORED_K5_MEMBERSHIP_AS_RECEIVED.csv').read_bytes()
        cls.candidate=read(CONFIG/'GLOBAL_REUSE_CANDIDATES.json')['rows'][0]

    def test_exact_stored_membership_order_sizes_and_n18(self):
        mapping=parse_k5_membership(self.membership,self.contract['ordered_ids'],
                                    baseline_clusters=self.contract['fixed_membership'])
        self.assertEqual([sum(v==c for v in mapping.values()) for c in range(5)],list(K5_SIZES))
        self.assertEqual(len(mapping),156)
        self.assertEqual(sum(K5_TRAIN_WINDOWS),110599)
        self.assertEqual(len([u for u,v in mapping.items() if v==3]),18)

    def test_tampered_membership_bytes_and_customer_reorder_rejected(self):
        with self.assertRaises(ForecastError):
            parse_k5_membership(self.membership+b'\n',self.contract['ordered_ids'])
        ids=list(self.contract['ordered_ids']);ids[0],ids[1]=ids[1],ids[0]
        with self.assertRaises(ForecastError):parse_k5_membership(self.membership,ids)
        altered=dict(self.contract['fixed_membership']);altered['U11']=2
        with self.assertRaises(ForecastError):
            parse_k5_membership(self.membership,self.contract['ordered_ids'],baseline_clusters=altered)

    def test_logical384_new_local360_and_test_model48_cells10(self):
        rows=job_plan(default_settings())
        self.assertEqual(len(rows),384)
        self.assertEqual(sum(row['method']=='global' for row in rows),24)
        self.assertEqual(sum(row['method']!='global' for row in rows),360)
        self.assertEqual({row['cluster'] for row in rows if row['method']!='global'},set(range(5)))
        for model in MODELS:self.assertEqual(sum(row['model']==model for row in rows),48)
        self.assertEqual(len(MODELS)*5*2,80)
        self.assertEqual(len(MODELS)*8,64)
        self.assertEqual(len(MODELS)*8*len(SEEDS),192)
        self.assertEqual(len(MODELS)*8*5,320)
        self.assertEqual(default_settings()['smoke']['states_if_all_paths_missing'],32)

    def test_exact_K3_models_preserved_and_budget_search_rejected(self):
        settings=default_settings()
        self.assertEqual(settings['models'],self.contract['settings']['models'])
        self.assertEqual(settings['cluster_sizes'],[41,41,36,18,20])
        self.assertFalse(settings['minimum_cluster_policy']['hard_gate'])
        for key,value in [('local_cap',5000),('l2sp_alpha',.2)]:
            changed=copy.deepcopy(settings);changed['models']['dlinear'][key]=value
            changed['budget_revision']={'revision_id':'not_allowed','reason':'test','evidence_phase':'MONITOR_OR_DEV',
                'recorded_before_test':True,'recorded_before_freeze':True}
            with self.assertRaises(ProtocolError):validate_settings(changed)

    def test_Global_reconstruction_keeps_original_generation_fingerprint(self):
        settings=default_settings();settings['device']='gpu'
        candidate=self.candidate
        spec=make_job_spec(settings,candidate['model'],candidate['seed'],'global',None,
            self.contract['ordered_ids'],candidate['source_data_semantic_identity'],self.contract['source'],
            self.contract['runtime_observation'])
        self.assertEqual(spec['fingerprint'],candidate['source_job_fingerprint'])
        self.assertEqual(reuse.generation_spec_digest(spec),candidate['source_job_fingerprint'])
        changed=copy.deepcopy(spec);changed['max_steps']+=1
        self.assertNotEqual(reuse.generation_spec_digest(changed),spec['fingerprint'])

    def test_reuse_dependency_rejects_actual_bank_order_and_sampling_changes(self):
        original=self.candidate['source_data_semantic_identity']
        prepared=SimpleNamespace(ids=list(self.contract['ordered_ids']),
            expected={'baseline_membership_csv_sha256':original['membership_csv_sha256']},
            k5_membership_identity={'csv_sha256':K5_MEMBERSHIP_SHA256})
        current=copy.deepcopy(original);current.update(membership_csv_sha256=K5_MEMBERSHIP_SHA256,
                                                       membership_assignment_digest=K5_ASSIGNMENT_DIGEST)
        self.assertTrue(reuse.compare_global_inputs(original,current,prepared)['actual_nonpartition_identity_equal'])
        for field in ('train','monitor','train_keys','monitor_keys'):
            changed=copy.deepcopy(current);changed[field]='0'*64
            with self.assertRaises(ForecastError):reuse.compare_global_inputs(original,changed,prepared)
        changed=copy.deepcopy(current);changed['ordered_ids']=list(reversed(changed['ordered_ids']))
        with self.assertRaises(ForecastError):reuse.compare_global_inputs(original,changed,prepared)
        changed=copy.deepcopy(current);changed['sampler_policy']['version']='OTHER'
        with self.assertRaises(ForecastError):reuse.compare_global_inputs(original,changed,prepared)

    def test_runtime_bytes_and_separate_shape48(self):
        self.assertEqual(file_identity(MODULE_DIR/'runtime.py')['sha256'],reuse.RUNTIME_SHA256)
        import inspect
        from jeet_forecast_k5_v1 import shape_k5
        source=inspect.getsource(shape_k5.shape_transfer_probe)
        self.assertIn('len(report["records"])==48',source)
        self.assertIn('[41,41,36,18,20]',source)
        self.assertNotIn('len(report["records"])==32',source)

    def test_default_Windows_native_evidence_paths_include_atomic_temporary_suffix(self):
        from jeet_forecast_k5_v1.common import stamp
        # Use the same path construction helper and actual stamp format as the
        # launcher; include hidden runtime temporaries and shared I/O suffixes.
        default_root=PureWindowsPath(r'D:\jeet_eweld')
        area=default_root/'eweld/results/forecast_spectral_k5_v1'
        executions=(area/'runs'/('main_v1_'+'a'*24),
                    area/'technical'/('main_v1_'+'a'*20))
        worker_token=stamp()+'_'+'b'*8
        paths=[]
        for execution in executions:
            for model in MODELS:
                job_id=f'{model}_seed777_global_all'
                relative=reuse.dependency_evidence_relative(job_id,token='c'*8)
                evidence=execution.joinpath(*relative.parts)
                for ending in ('request.json','response.json','console.txt'):
                    item=evidence/('verify_global_native_'+worker_token+'_'+ending)
                    paths.append(item)
                    if ending.endswith('.json'):paths.append(item.with_name(item.name+'.tmp.'+'d'*32))
                timing=evidence/('WORKER_TIMING_'+worker_token+'.json')
                paths.append(timing.with_name(timing.name+'.tmp.'+'d'*32))
                native=evidence/'native'
                report=native/'NATIVE_GLOBAL_DEPENDENCY_REPORT.json'
                paths.append(report.with_name(report.name+'.tmp.'+'d'*32))
                identity=native/'native_source_identity.json'
                paths.append(identity.with_name('.'+identity.name+'.'+'d'*32+'.tmp'))
                paths.extend(native/'native_sources'/(name+'.py.txt') for name in
                    ('model_class','_create_windows','_sample_windows','_normalization','_parse_windows',
                     '_compute_valid_loss','forward','training_step','validation_step',
                     'on_validation_epoch_end','configure_optimizers','temporal_scaler_class'))
        longest=max(paths,key=lambda path:len(str(path)))
        self.assertLess(len(str(longest)),250,str(longest))
        self.assertEqual(len(str(longest)),239)
        with self.assertRaises(ForecastError):reuse.dependency_evidence_relative('../outside',token='c'*8)
        with self.assertRaises(ForecastError):reuse.dependency_evidence_relative('dlinear_seed42_global_all',token='../escape')

    def test_worker_never_trains_production_Global_as_reuse_fallback(self):
        from jeet_forecast_k5_v1 import worker,runtime
        inputs=SimpleNamespace(ids=list(self.contract['ordered_ids']),ids_by_cluster={})
        request={'root':str(ROOT),'kind':'train','spec':{'method':'global',
                 'ids':inputs.ids,'technical_only':False}}
        with patch.object(worker,'owned_environment'),patch.object(worker,'PreparedInputs',return_value=inputs),\
             patch.object(runtime,'train_job') as fit:
            with self.assertRaises(ForecastError):worker.execute(request)
            fit.assert_not_called()


class GlobalImportTransactionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);self.root=root
        self.contract=read(CONFIG/'reference/K3_EXECUTION_CONTRACT_AS_RECEIVED.json')
        self.settings=default_settings();self.settings['device']='gpu'
        self.candidate=copy.deepcopy(read(CONFIG/'GLOBAL_REUSE_CANDIDATES.json')['rows'][0])
        self.ids=self.contract['ordered_ids'];self.original_input=self.candidate['source_data_semantic_identity']
        self.current_input=copy.deepcopy(self.original_input)
        self.current_input.update(membership_csv_sha256=K5_MEMBERSHIP_SHA256,membership_assignment_digest=K5_ASSIGNMENT_DIGEST)
        self.partition={'method':'spectral_nn_k05','cluster_seed':42,'cluster_sizes':list(K5_SIZES),
            'csv_sha256':K5_MEMBERSHIP_SHA256,'assignment_digest':K5_ASSIGNMENT_DIGEST,
            'config_relative_path':'eweld/configs/forecast_spectral_k5_v1/STORED_K5_MEMBERSHIP_AS_RECEIVED.csv'}
        self.spec=make_job_spec(self.settings,self.candidate['model'],self.candidate['seed'],'global',None,
            self.ids,self.original_input,self.contract['source'],self.contract['runtime_observation'])
        self.run=root/'eweld/results/forecast_k3_8model_v1/runs/accepted_fixture'
        self.source=self.run/'jobs'/self.spec['job_id'];self.source.mkdir(parents=True)
        (self.run/'EXECUTION_CONTRACT.json').write_bytes((CONFIG/'reference/K3_EXECUTION_CONTRACT_AS_RECEIVED.json').read_bytes())
        write(config_dir(root)/'K3_BASELINE_REFERENCE.json',{'run_relative_path':self.run.relative_to(root).as_posix(),
            'execution_fingerprint':reuse.K3_EXECUTION_FINGERPRINT,'contract_sha256':reuse.K3_CONTRACT_SHA256})
        # The fixture supplies a small known-byte selected binary and a mocked
        # native tensor inspection. Production candidates are still sealed.
        binary=b'fixture selected state, never a real trained model'
        (self.source/'best_state.pt').write_bytes(binary)
        digest=hashlib.sha256(binary).hexdigest();self.candidate['recorded_best_sha256']=digest
        from jeet_forecast_k5_v1 import runtime
        _,fit=runtime.effective_fit_config(MODULE_DIR/'vendor/jeet_original',self.spec)
        versions={key:self.contract['runtime_observation'][key] for key in
                  ('python','torch','neuralforecast','pytorch-lightning','numpy','package_versions')}
        identity={key:self.spec[key] for key in ('model','method','seed','history','horizon','ids','fingerprint')}
        identity.update(backend_version=runtime.BACKEND_VERSION,runtime_adapter_sha256=reuse.RUNTIME_SHA256,
            source_builder_sha256=file_identity(MODULE_DIR/'vendor/jeet_original'/runtime.SOURCE_MODEL_PATH)['sha256'],
            source_helper_sha256={name:file_identity(MODULE_DIR/'vendor/jeet_original'/name)['sha256'] for name in
                (runtime.SOURCE_MODEL_PATH,runtime.SOURCE_WORKER_PATH,runtime.SOURCE_LIBRARY_PATH)},
            runtime_versions=versions,fit_contract=fit)
        self.summary={'status':'COMPLETE','fingerprint':self.spec['fingerprint'],'model':self.spec['model'],
            'method':'global','seed':self.spec['seed'],'ids':self.ids,'technical_only':False,'fit_contract':fit,
            'best_state_sha256':digest,'best_state_path':str(self.source/'best_state.pt'),
            'best_step':200,'end_step':400,'best_monitor_loss':1.0,'best_state_restored':True,
            'stop_reason':'native_monitor_early_stopping','wall_seconds':123.0,'cumulative_wall_seconds':123.0}
        write(self.source/'FORECAST_JOB.json',self.spec)
        write(self.source/'training_summary.json',self.summary)
        write(self.source/'job_identity.json',identity)
        write(self.source/'best_state_identity.json',{'fingerprint':self.spec['fingerprint'],'sha256':digest})
        write(self.source/'constructor_audit.json',{'fit_contract':fit})
        write(self.source/'native_source_identity.json',{'fixture_native':'validated_by_stub'})
        write(self.source/'fitting_window_summary.json',{'train':{'ids':self.ids,
            'value_mask_window_digest':self.original_input['train'],'keys_digest':self.original_input['train_keys']},
            'monitor':{'ids':self.ids,'value_mask_window_digest':self.original_input['monitor'],
            'keys_digest':self.original_input['monitor_keys']},'no_selection_or_test_payload_opened':True})
        prepared=SimpleNamespace(ids=self.ids,
            expected={'baseline_membership_csv_sha256':self.original_input['membership_csv_sha256']},
            k5_membership_identity=self.partition,
            audit=lambda:{'input_identities':self.contract['preparation_identity']})
        target_run=root/'eweld/results/forecast_spectral_k5_v1/runs/fixture'
        self.coordinator=SimpleNamespace(root=root,run_dir=target_run,execution_dir=target_run,prepared=prepared,
            settings=self.settings,runtime=self.contract['runtime_observation'],source={'fingerprint':'c'*64},
            contract={'execution_fingerprint':'d'*64},draft_fingerprint='e'*64,
            input_identity=lambda ids,technical=False:copy.deepcopy(self.current_input))
        self.entry={'job_id':self.spec['job_id'],'model':self.spec['model'],'seed':self.spec['seed'],
                    'method':'global','cluster':None,'job_dir':str(target_run/'jobs'/self.spec['job_id'])}
        self.destination=Path(self.entry['job_dir'])
        self.native_calls=[]
        self.source_guard=reuse._source_files
        def worker(*args,**kwargs):
            self.native_calls.append((args,kwargs))
            return {'status':'PASS','generation_fingerprint':self.spec['fingerprint'],
                'best_state_sha256':self.candidate['recorded_best_sha256'],'strict_state_restore_exact':True,
                'native_source_identity_equal':True,'new_fit_count':0,'new_predict_count':0,
                'actual_native_module_files':[{'absolute_path':str(MODULE_DIR/'runtime.py'),**file_identity(MODULE_DIR/'runtime.py')}]}
        for context in (patch.object(reuse,'_candidate',return_value=self.candidate),
            patch.object(reuse,'_source_files',return_value=[{'path':'runtime.py',**file_identity(MODULE_DIR/'runtime.py')}]),
            patch('jeet_forecast_k5_v1.coordinator.worker_call',side_effect=worker)):
            context.start();self.addCleanup(context.stop)

    def test_import_preserves_generation_and_original_summary_and_cache(self):
        result=reuse.import_global_dependency(self.coordinator,self.entry)
        self.assertTrue(result['reused']);self.assertFalse(result['new_fit_performed'])
        self.assertEqual(read(self.destination/'FORECAST_JOB.json'),self.spec)
        self.assertEqual(read(self.destination/'GENERATION_TRAINING_SUMMARY.json'),self.summary)
        self.assertEqual(read(self.destination/'REUSE_AUDIT.json')['consumer_execution_fingerprint'],'d'*64)
        self.assertEqual(read(self.destination/'GLOBAL_DEPENDENCY_PROOF.json')['source_generation_fingerprint'],self.spec['fingerprint'])
        first=file_identity(self.destination/'training_summary.json')
        reuse.import_global_dependency(self.coordinator,self.entry)
        self.assertEqual(file_identity(self.destination/'training_summary.json'),first)
        self.assertEqual(len(self.native_calls),1)
        self.assertEqual(read(self.source/'training_summary.json'),self.summary)

    def test_tampered_source_binary_is_rejected_before_completion_or_native_probe(self):
        (self.source/'best_state.pt').write_bytes(b'corrupt')
        with self.assertRaises(ForecastError):reuse.import_global_dependency(self.coordinator,self.entry)
        self.assertFalse((self.destination/'training_summary.json').exists())
        self.assertEqual(self.native_calls,[])

    def test_current_runtime_vendor_source_guards_remain_active(self):
        import jeet_portable.common as shared
        path=self.root/'eweld/code/jeet_portable/common.py';path.parent.mkdir(parents=True)
        shutil.copyfile(shared.__file__,path)
        checked=self.source_guard(self.root,self.spec,self.contract,initial_import=False)
        self.assertTrue(any(row['path']=='runtime.py' for row in checked))
        actual_sha=reuse.sha256_file
        def changed_runtime(path):
            return '0'*64 if Path(path)==MODULE_DIR/'runtime.py' else actual_sha(path)
        with patch.object(reuse,'sha256_file',side_effect=changed_runtime):
            with self.assertRaises(ForecastError):
                self.source_guard(self.root,self.spec,self.contract,initial_import=False)

    def test_reordered_current_Global_bank_is_not_imported(self):
        self.current_input['ordered_ids']=list(reversed(self.ids))
        with self.assertRaises(ForecastError):reuse.import_global_dependency(self.coordinator,self.entry)
        self.assertFalse((self.destination/'training_summary.json').exists())

    def test_corrupt_import_proof_or_completion_is_rejected(self):
        reuse.import_global_dependency(self.coordinator,self.entry)
        path=self.destination/'GLOBAL_DEPENDENCY_PROOF.json';proof=read(path)
        proof['current_consumer_execution_fingerprint']='0'*64;write(path,proof)
        with self.assertRaises(ForecastError):reuse.expected_global_spec(self.coordinator,self.entry)

    def test_interrupted_copy_has_no_completion_and_can_resume_identically(self):
        original=reuse._copy_identical;count=[0]
        def interrupt(src,dest):
            count[0]+=1
            if count[0]==3:raise OSError('fixture interrupted copy')
            return original(src,dest)
        with patch.object(reuse,'_copy_identical',side_effect=interrupt):
            with self.assertRaises(OSError):reuse.import_global_dependency(self.coordinator,self.entry)
        self.assertTrue((self.destination/'REUSE_IMPORT_PLAN.json').is_file())
        self.assertFalse((self.destination/'training_summary.json').exists())
        result=reuse.import_global_dependency(self.coordinator,self.entry)
        self.assertEqual(result['fingerprint'],self.spec['fingerprint'])
        self.assertTrue((self.destination/'training_summary.json').is_file())

    def test_imported_generation_evidence_and_fit_summary_tampering_rejected(self):
        reuse.import_global_dependency(self.coordinator,self.entry)
        path=self.destination/'training_summary.json';summary=read(path);summary['wall_seconds']=0.0;write(path,summary)
        with self.assertRaises(ForecastError):reuse.expected_global_spec(self.coordinator,self.entry)

    def test_metadata_only_reuse_and_local_or_smoke_dependency_rejected(self):
        with self.assertRaises(ForecastError):reuse.verify_global_dependency(self.coordinator,self.entry,False)
        bad=dict(self.entry,method='scratch',cluster=0)
        with self.assertRaises(ForecastError):reuse.import_global_dependency(self.coordinator,bad)


if __name__=='__main__':
    unittest.main()
