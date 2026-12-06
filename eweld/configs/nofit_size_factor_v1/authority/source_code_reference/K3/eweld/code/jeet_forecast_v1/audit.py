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
    check('fixed_original_K3',settings.get('cluster_sizes')==[66,48,42] and
          len(ordered)==156 and len(set(ordered))==156 and settings.get('cluster_seed')==42 and
          (settings.get('minimum_cluster_policy') or {}).get('hard_gate') is False)
    check('current_source_equals_frozen',bool(source_fingerprint) and source_fingerprint==(contract.get('source') or {}).get('fingerprint'))
    actual_set={(e.get('model'),e.get('seed'),e.get('method'),e.get('cluster')) for e in job_index.values()}
    expected={(m,s,k,c) for m in MODELS for s in SEEDS for c,k in
              [(None,'global')]+[(c,k) for c in range(3) for k in ('scratch','full_ft','l2sp')]}
    check('complete_240_path_matrix',len(job_index)==240 and actual_set==expected)
    completed=0;fallbacks=0;failed=[];jobs=[]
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
                if ok:completed+=1
            else:ok=False
        except Exception as exc:
            ok=False;failed.append({'job_id':name,'error':str(exc)})
        if not ok and not any(x['job_id']==name for x in failed):failed.append({'job_id':name,'status':state})
        jobs.append({'job_id':name,'status':state,'verified':bool(ok),'fingerprint':spec.get('fingerprint'),
                     'best_state_sha256':s.get('best_state_sha256'),'actual_local_train_n':s.get('actual_local_train_customers')})
    check('all_fit_or_structural_paths_accounted_for',len(jobs)==240 and not failed,
          {'completed_neural_fits':completed,'structural_global_fallbacks':fallbacks,'failed_or_missing':failed})
    cells=calibration.get('cells',[])
    cell_expected={(m,k,c) for m in MODELS for k in ('full_ft','l2sp') for c in range(3)}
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
        if not ok:bad_cells.append({'model':key[0],'method':key[1],'cluster':key[2],'status':cell.get('status')})
    check('three_seed_DEV_calibration',calibration.get('status')=='COMPLETE' and
          calibration.get('expected_seeds')==list(SEEDS) and not calibration.get('technical_only') and
          calibration.get('primary_three_seed_eligible') is True and
          len(cells)==48 and cell_actual==cell_expected and not bad_cells and not calibration.get('prediction_failures'),bad_cells)
    check('all_eight_outputs_on_all_eight_models',len(metrics.get('summary',[]))==64 and
          {(r.get('model'),r.get('method')) for r in metrics.get('summary',[])}=={(m,o) for m in MODELS for o in OUTPUTS})
    check('all_primary_rows_complete',metrics.get('status')=='COMPLETE' and metrics.get('primary_complete') is True and
          metrics.get('expected_seeds')==list(SEEDS) and metrics.get('technical_only') is False and metrics.get('role')=='test' and
          all(r.get('status')=='COMPLETE' and r.get('primary_three_seed_eligible') is True and
              r.get('expected_customers',0)>0 and r.get('expected_customers')==r.get('complete_customers') and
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
    required_files={'SUMMARY_64.csv','SUPPORT.json'}
    check('evaluation_table_and_support_hashes',required_files.issubset(metrics.get('files',{})) and not bad_files,bad_files)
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
          metrics.get('test_status')=='POST_HOC_EXTERNAL_EXTENSION_2021_ALREADY_OBSERVED_B3')
    result={'schema':'JEET_EWELD8_EXECUTION_AUDIT_V1',
        'status':'PASS' if all(c['status']=='PASS' for c in checks) else 'INCOMPLETE',
        'scope':'Execution contract and recorded value/key/lineage checks; not independent scientific replication or manuscript approval',
        'checks':checks,'job_evidence':jobs,'completed_neural_fits':completed,
        'structural_global_fallback_count':fallbacks,'expected_paths':240,
        'new_experiment_is_post_hoc_external_extension':True,'test_2021_previously_observed_in_B3':True,
        'all_raw_cache_889_reaudit_claimed':False,'calibration_fingerprint':calibration.get('coefficient_fingerprint'),
        'evaluation_fingerprint':metrics.get('evaluation_fingerprint'),
        'execution_fingerprint':contract.get('execution_fingerprint'),'recorded_at':utc_now()}
    dump_json(run_dir/'EXECUTION_AUDIT.json',result)
    return result
