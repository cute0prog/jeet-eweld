"""Execution-contract audit over actual completed records, not paper acceptance."""
from __future__ import annotations

from pathlib import Path
import math
import re

from .common import MODELS,SEEDS,OUTPUTS,dump_json,file_identity,fingerprint,load_json,safe_relative,utc_now
from .protocol import canonical_digest


def write_execution_audit(run_dir, contract, job_index, calibration, metrics, *, source_fingerprint):
    run_dir=Path(run_dir);checks=[]
    fitted={'COMPLETE','REUSED_VERIFIED','IMPORTED_VERIFIED'}
    def finite(value):
        return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
    def check(name,condition,detail=None):
        checks.append({'check':name,'status':'PASS' if condition else 'INCOMPLETE_OR_FAIL','detail':detail})
    check('frozen_before_this_run_test',contract.get('status')=='FROZEN_BEFORE_TEST' and
          contract.get('created_before_this_run_test_values_opened') is True)
    settings=contract.get('settings') or {};ordered=contract.get('ordered_ids') or []
    check('fixed_stored_spectral_K5',settings.get('cluster_sizes')==[41,41,36,18,20] and
          len(ordered)==156 and len(set(ordered))==156 and settings.get('cluster_seed')==42 and
          (settings.get('minimum_cluster_policy') or {}).get('hard_gate') is False)
    check('frozen_runtime_and_statistical_implementation',
          file_identity(Path(__file__).parent/'runtime.py')['sha256']=='c27fe40fd5c668a33b556a0f2bd737f7cf6c84eec696fc87523fa9ec81cfc6d6' and
          file_identity(Path(__file__).parent/'statistics.py')['sha256']=='e55a5600ea20e02c31d03678911ce5aaea6b28753279a5c777324a0b8a573f37')
    check('current_source_equals_frozen',bool(source_fingerprint) and source_fingerprint==(contract.get('source') or {}).get('fingerprint'))
    actual_set={(e.get('model'),e.get('seed'),e.get('method'),e.get('cluster')) for e in job_index.values()}
    expected={(m,s,k,c) for m in MODELS for s in SEEDS for c,k in
              [(None,'global')]+[(c,k) for c in range(5) for k in ('scratch','full_ft','l2sp')]}
    check('complete_384_path_matrix',len(job_index)==384 and actual_set==expected)
    completed=0;fallbacks=0;failed=[];jobs=[];imported_globals=0;new_local_completed=0
    for name,e in job_index.items():
        spec=e.get('spec') or {};s=e.get('summary') or {};state=e.get('status')
        try:
            ok=(isinstance(spec.get('fingerprint'),str) and bool(re.fullmatch(r'[0-9a-f]{64}',spec['fingerprint'])) and
                s.get('fingerprint')==spec.get('fingerprint') and spec.get('technical_only') is False and
                s.get('technical_only') is False and
                (spec.get('model'),spec.get('seed'),spec.get('method'),spec.get('cluster'))==
                (e.get('model'),e.get('seed'),e.get('method'),e.get('cluster')))
            if state=='STRUCTURAL_GLOBAL_FALLBACK':
                parent=job_index.get(e.get('virtual_global_job_id'),{})
                ok=ok and spec.get('method') in ('full_ft','l2sp') and s.get('neural_fit_completed') is False and s.get('actual_local_train_customers')==0
                ok=ok and parent.get('model')==e['model'] and parent.get('seed')==e['seed'] and parent.get('method')=='global'
                ok=ok and parent.get('status') in fitted and spec.get('anchor_state_sha256')== (parent.get('summary') or {}).get('best_state_sha256')
                if ok:fallbacks+=1
            elif state in fitted:
                path=Path(e['job_dir'])/'best_state.pt'
                ok=ok and file_identity(path)['sha256']==s.get('best_state_sha256') and s.get('best_state_restored') is True
                best,end,cap=s.get('best_step'),s.get('end_step'),spec.get('max_steps')
                ok=ok and all(isinstance(x,int) and not isinstance(x,bool) for x in (best,end,cap)) and 0<best<=end<=cap
                ok=ok and s.get('stop_reason') in ('max_steps','native_monitor_early_stopping')
                ok=ok and (end==cap if s.get('stop_reason')=='max_steps' else end<cap)
                ok=ok and finite(s.get('best_monitor_loss'))
                if s.get('resumed_from_full_checkpoint'):
                    ok=ok and s.get('resume_audit',{}).get('full_state_qualification',{}).get('status')=='PASS'
                if spec.get('method') == 'global':
                    proof_path=Path(e['job_dir'])/'GLOBAL_DEPENDENCY_PROOF.json'
                    proof=load_json(proof_path)
                    reuse=load_json(Path(e['job_dir'])/'REUSE_AUDIT.json')
                    ok=ok and state=='IMPORTED_VERIFIED' and proof.get('status')=='PASS'
                    ok=ok and proof.get('source_generation_fingerprint')==spec.get('fingerprint')
                    ok=ok and proof.get('source_best_state_sha256')==s.get('best_state_sha256')
                    ok=ok and proof.get('current_consumer_execution_fingerprint')==contract.get('execution_fingerprint')
                    ok=ok and reuse.get('status')=='IMPORTED_VERIFIED' and reuse.get('reuse_kind')=='K3_GLOBAL_DEPENDENCY_IMPORT'
                    ok=ok and reuse.get('new_fit_performed') is False and reuse.get('prediction_or_calibration_imported') is False
                    ok=ok and reuse.get('dependency_proof_sha256')==file_identity(proof_path)['sha256']
                    ok=ok and proof.get('current_consumer_source_fingerprint')==source_fingerprint
                    ok=ok and proof.get('source_execution_fingerprint')=='826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94'
                    ok=ok and proof.get('actual_binary_rehashed') is True and proof.get('actual_TRAIN_MONITOR_reconsumed') is True
                    native=proof.get('native_verification') or {}
                    ok=ok and native.get('status')=='PASS' and native.get('strict_state_restore_exact') is True and native.get('native_source_identity_equal') is True
                    scientific={k:v for k,v in proof.items() if k not in ('verification_wall_seconds','native_probe_reused_within_this_invocation','verified_at','dependency_proof_fingerprint')}
                    ok=ok and canonical_digest(scientific)==proof.get('dependency_proof_fingerprint')==reuse.get('dependency_proof_fingerprint')
                    for item in reuse.get('files',[]):
                        ok=ok and file_identity(safe_relative(Path(e['job_dir']),item['path']))=={k:item.get(k) for k in ('sha256','bytes')}
                    if ok:imported_globals+=1
                else:
                    ok=ok and state!='IMPORTED_VERIFIED'
                    ok=ok and s.get('actual_local_train_customers')==[41,41,36,18,20][spec['cluster']]
                    if ok:new_local_completed+=1
                if ok:completed+=1
            else:ok=False
        except Exception as exc:
            ok=False;failed.append({'job_id':name,'error':str(exc)})
        if not ok and not any(x['job_id']==name for x in failed):failed.append({'job_id':name,'status':state})
        jobs.append({'job_id':name,'status':state,'verified':bool(ok),'fingerprint':spec.get('fingerprint'),
                     'best_state_sha256':s.get('best_state_sha256'),'actual_local_train_n':s.get('actual_local_train_customers')})
    check('all_fit_or_structural_paths_accounted_for',len(jobs)==384 and not failed,
          {'completed_neural_fits':completed,'structural_global_fallbacks':fallbacks,'failed_or_missing':failed})
    cells=calibration.get('cells',[])
    cell_expected={(m,k,c) for m in MODELS for k in ('full_ft','l2sp') for c in range(5)}
    cell_actual={(c.get('model'),c.get('method'),c.get('cluster')) for c in cells}
    bad_cells=[]
    for cell in cells:
        key=(cell.get('model'),cell.get('method'),cell.get('cluster'))
        ok=key in cell_expected and cell.get('status') in ('COMPLETE','STRUCTURAL_GLOBAL_FALLBACK') and cell.get('technical_only') is False
        ok=ok and cell.get('expected_seeds')==list(SEEDS) and cell.get('completed_seed_count')==3
        ok=ok and all(finite(cell.get(field)) and 0<=cell[field]<=1 for field in ('lambda_fixed','lambda_hierarchical'))
        if cell.get('status')=='STRUCTURAL_GLOBAL_FALLBACK':
            ok=ok and cell.get('neural_fit_completed') is False and cell.get('actual_local_train_n')==0
            ok=ok and cell.get('lambda_fixed')==0 and cell.get('lambda_hierarchical')==0
        if cell.get('status') == 'COMPLETE':
            n=[41,41,36,18,20][key[2]] if key in cell_expected else None
            ok=ok and cell.get('actual_local_train_n')==n and cell.get('n0')==75
            ok=ok and finite(cell.get('nominal_size_factor')) and math.isclose(cell['nominal_size_factor'],n/(n+75.0),rel_tol=1e-12,abs_tol=1e-12)
        if not ok:bad_cells.append({'model':key[0],'method':key[1],'cluster':key[2],'status':cell.get('status')})
    check('global24_import_and_local360_accounted', imported_globals==24 and new_local_completed+fallbacks==360,
          {'imported_global_states':imported_globals,'new_local_fits':new_local_completed,'structural_fallbacks':fallbacks})
    check('three_seed_DEV_calibration',calibration.get('status')=='COMPLETE' and
          calibration.get('expected_seeds')==list(SEEDS) and not calibration.get('technical_only') and
          calibration.get('primary_three_seed_eligible') is True and
          len(cells)==80 and cell_actual==cell_expected and not bad_cells and not calibration.get('prediction_failures'),bad_cells)
    check('all_eight_outputs_on_all_eight_models',len(metrics.get('summary',[]))==64 and
          {(r.get('model'),r.get('method')) for r in metrics.get('summary',[])}=={(m,o) for m in MODELS for o in OUTPUTS})
    check('all_primary_rows_complete',metrics.get('status')=='COMPLETE' and metrics.get('primary_complete') is True and
          metrics.get('expected_seeds')==list(SEEDS) and metrics.get('technical_only') is False and metrics.get('role')=='test' and
          all(r.get('status')=='COMPLETE' and r.get('primary_three_seed_eligible') is True and
              r.get('expected_customers')==153 and r.get('complete_customers')==153 and
              all(finite(r.get(k)) and r[k]>=0 for k in ('mean_customer_mae','mean_customer_rmse','mean_customer_smape'))
              for r in metrics.get('summary',[])))
    check('scoring_exact_keys_targets_and_lineage',not metrics.get('calibration_lineage_mismatches') and
          not metrics.get('prediction_failures_this_call') and bool(calibration.get('coefficient_fingerprint')) and
          metrics.get('calibration_fingerprint')==calibration.get('coefficient_fingerprint'))
    bad_files=[]
    for relative,identity in metrics.get('files',{}).items():
        try:
            # CSV identities additionally contain row counts; they are not file bytes metadata.
            expected_file={'sha256':identity['sha256'],'bytes':identity['bytes']}
            if file_identity(safe_relative(run_dir/'evaluation',relative))!=expected_file:bad_files.append(relative)
        except Exception:bad_files.append(relative)
    required_files={'SUMMARY_64.csv','SUPPORT.json','CUSTOMER.csv','CUSTOMER_SEED.csv','SEED_SUMMARY.csv','CLUSTER_SUMMARY.csv','NOFIT_DIAGNOSTIC.json'}
    check('K5_result_row_counts',metrics.get('cluster_actual_rows')==320 and metrics.get('cluster_expected_rows')==320 and
          metrics.get('seed_actual_rows')==192 and metrics.get('seed_expected_rows')==192)
    check('evaluation_table_and_support_hashes',required_files.issubset(metrics.get('files',{})) and not bad_files,bad_files)
    exact_support={};comparison={};comparison_bad=[]
    try:
        exact_support=load_json(run_dir/'K3_K5_TEST_SUPPORT_AUDIT.json')
        support_identity=file_identity(run_dir/'K3_K5_TEST_SUPPORT_AUDIT.json')['sha256']
        check('actual_K3_K5_TEST_keys_targets_before_scoring',exact_support.get('status')=='PASS' and
              exact_support.get('verified_customers')==153 and exact_support.get('actual_npz_bytes_rehashed') is True and
              exact_support.get('actual_origins_and_targets_compared') is True and
              exact_support.get('consumer_execution_fingerprint')==contract.get('execution_fingerprint') and
              metrics.get('k3_k5_exact_support_audit_sha256')==support_identity)
        comparison=load_json(run_dir/'comparison_k3/COMPARISON.json')
        for relative, identity in comparison.get('tables',{}).items():
            if file_identity(safe_relative(run_dir/'comparison_k3',relative))!={k:identity.get(k) for k in ('sha256','bytes')}:
                comparison_bad.append(relative)
        check('paired_K3_K5_full153_results',comparison.get('status')=='COMPLETE' and comparison.get('primary_complete') is True and
              comparison.get('original_customers')==153 and comparison.get('expected_seeds')==list(SEEDS) and
              comparison.get('exact_support_audit_sha256')==support_identity and
              comparison.get('k5_evaluation_fingerprint')==metrics.get('evaluation_fingerprint') and
              comparison.get('ci_or_p_values_computed') is False and comparison.get('support_reduced') is False and
              len(comparison.get('summary',[]))==64 and not comparison_bad,comparison_bad)
    except Exception as exc:
        check('K3_K5_support_and_comparison_evidence_readable',False,str(exc))
    check('no_fit_contributions_reconcile',metrics.get('no_fit_contribution_status')=='COMPLETE')
    pretest=[]
    for name in ('DATA_ACCESS_AUDIT_TRAIN_DEV.json','DATA_ACCESS_AUDIT_CALIBRATION.json'):
        path=run_dir/name
        try:
            r=load_json(path)
            pretest.append(r.get('test_value_access_allowed') is False and not any(
                str(x.get('relative_path','')).replace('\\','/').startswith('hourly_test2021/') or
                str(x.get('relative_path','')).replace('\\','/')=='windows_test.csv'
                for x in r.get('access_log',[])))
        except Exception:pretest.append(False)
    check('pretest_commands_did_not_consume_TEST_payloads',all(pretest))
    check('metric_policy_no_ensemble_no_inferential_claim',metrics.get('predictions_ensembled_before_metrics') is False and
          metrics.get('inferential_tests_performed') is False)
    check('post_hoc_scope_preserved',contract.get('test_was_previously_observed_in_B3') is True and
          contract.get('fresh_confirmatory_holdout_claim') is False and
          metrics.get('test_status')=='POST_HOC_SPECTRAL_K3_K5_PARTITION_SENSITIVITY_2021_ALREADY_OBSERVED')
    result={'schema':'JEET_EWELD_K5_EXECUTION_AUDIT_V1',
        'status':'PASS' if all(c['status']=='PASS' for c in checks) else 'INCOMPLETE',
        'scope':'Execution contract and recorded value/key/lineage checks; not independent scientific replication or manuscript approval',
        'checks':checks,'job_evidence':jobs,'completed_neural_states':completed,
        'imported_global_states':imported_globals,'new_local_fits':new_local_completed,
        'imported_global_fits_are_historical_not_new_K5_training':True,
        'structural_global_fallback_count':fallbacks,'expected_paths':384,
        'new_experiment_is_post_hoc_partition_sensitivity':True,'pure_K_causal_effect_claim':False,'test_2021_previously_observed_in_B3':True,
        'all_raw_cache_889_reaudit_claimed':False,'calibration_fingerprint':calibration.get('coefficient_fingerprint'),
        'evaluation_fingerprint':metrics.get('evaluation_fingerprint'),
        'execution_fingerprint':contract.get('execution_fingerprint'),'recorded_at':utc_now()}
    dump_json(run_dir/'EXECUTION_AUDIT.json',result)
    return result
