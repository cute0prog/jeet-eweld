"""Read-only candidate inventory and exact-content completed-fit reuse.

Legacy B3 evidence is preserved. Same cohort counts or a different archive ZIP
alone prove neither compatibility nor incompatibility. This runner only imports
completed states whose entire new scientific identity can be verified. Legacy
states without the required evidence remain NOT_PROVEN, never labelled reused.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import uuid

from .common import (assert_no_reparse, dump_json, file_identity, load_json,
                     require, safe_relative, sha256_file, utc_now)


REQUIRED_PROOF = (
    'TRAIN_MONITOR_values_masks_window_digests', 'fixed_membership_channel_order',
    'history_horizon_scaler_model_seed_initialization', 'source_runtime_versions',
    'cap_lr_optimizer_scheduler_earlystop_policy', 'best_checkpoint_content_identity',
    'prediction_key_unit_and_DEV_definition_for_prediction_or_coefficient_reuse')


def inventory(reuse_root):
    result={'schema':'JEET_EWELD8_REUSE_REGISTER_V1', 'recorded_at':utc_now(),
            'required_proof':list(REQUIRED_PROOF), 'candidates':[],
            'packaging_hash_alone_is_not_a_reuse_decision':True,
            'same_156_K3_counts_alone_are_not_identity':True,
            'old_results_modified':False, 'planned_states_before_reuse':240,
            'claimed_new_fits_after_reuse':None}
    if reuse_root is None:
        result.update(status='NOT_AVAILABLE',reason='No prior artifact location supplied; current run completions are verified separately.')
        return result
    root=assert_no_reparse(Path(reuse_root).resolve())
    require(root.is_dir(),'ReuseRoot must be an existing local evidence directory, not a ZIP or remote path')
    result['candidate_root']=str(root)
    for folder,dirs,files in os.walk(root,followlinks=False):
        base=Path(folder)
        dirs[:]=sorted(d for d in dirs if not d.startswith('.') and d not in
            {'inputs','cache','predictions','hourly_pretest','hourly_test2021','node_modules','checkpoints','returns','__pycache__'})
        assert_no_reparse(base)
        if 'FORECAST_JOB.json' in files:
            p=base/'FORECAST_JOB.json'
            try:
                spec=load_json(p)
                summary_path=base/'training_summary.json'
                if not summary_path.is_file():
                    result['candidates'].append({'directory':str(base),'status':'INCOMPLETE_NOT_IMPORTED','reason':'No completed fit summary'})
                    continue
                summary=load_json(summary_path)
                best=base/'best_state.pt'
                if summary.get('status')!='COMPLETE':
                    status='INCOMPLETE_NOT_IMPORTED'
                elif spec.get('fingerprint')!=summary.get('fingerprint') or not best.is_file() or sha256_file(best)!=summary.get('best_state_sha256'):
                    status='REJECTED_INCONSISTENT_EVIDENCE'
                else:
                    status='CANDIDATE_EXACT_JOB_MATCH_REQUIRED'
                result['candidates'].append({'directory':str(base),'job_id':spec.get('job_id'),
                    'fingerprint':spec.get('fingerprint'),'status':status,
                    'model':spec.get('model'),'seed':spec.get('seed'),
                    'best_state_sha256':summary.get('best_state_sha256')})
            except Exception as exc:
                result['candidates'].append({'directory':str(base),'status':'REJECTED_UNREADABLE_EVIDENCE',
                                            'reason':type(exc).__name__+': '+str(exc)})
        elif 'training_summary.json' in files or 'job_summary.json' in files:
            result['candidates'].append({'directory':str(base),'status':'LEGACY_NOT_PROVEN',
                'reason':'No verified portable scientific job specification; legacy accepted result is preserved. No automatic weights or lambda import.',
                'required_proof':list(REQUIRED_PROOF)})
    result['status']='INVENTORIED_NOT_YET_MATCHED'
    return result


def try_import_completed(spec,job_dir,register):
    """Import only a complete exact compatible fit, never a weights-only resume."""
    job_dir=Path(job_dir)
    if (job_dir/'training_summary.json').exists() or (job_dir/'checkpoints').exists():
        return None
    candidates=[r for r in register.get('candidates',[]) if
        r.get('status')=='CANDIDATE_EXACT_JOB_MATCH_REQUIRED' and r.get('fingerprint')==spec['fingerprint']]
    if not candidates and (job_dir/'REUSE_IMPORT_PLAN.json').is_file():
        pending=load_json(job_dir/'REUSE_IMPORT_PLAN.json')
        require(pending['fingerprint']==spec['fingerprint'],'Interrupted import identity differs')
        candidates=[{'directory':pending['source_directory'],'fingerprint':spec['fingerprint'],
                     'status':'CANDIDATE_EXACT_JOB_MATCH_REQUIRED'}]
        register.setdefault('candidates',[]).append(candidates[0])
    if not candidates:return None
    record=candidates[0];source=assert_no_reparse(record['directory'])
    original=load_json(source/'FORECAST_JOB.json');summary=load_json(source/'training_summary.json')
    require(original['fingerprint']==spec['fingerprint']==summary['fingerprint'], 'Reuse scientific identity changed')
    require(summary.get('status')=='COMPLETE' and not summary.get('technical_only'), 'Smoke/incomplete fit cannot satisfy final reuse')
    require(sha256_file(source/'best_state.pt')==summary['best_state_sha256'], 'Reuse best checkpoint changed')
    identity=load_json(source/'job_identity.json')
    require(identity.get('fingerprint')==spec['fingerprint'], 'Native reuse identity differs')
    expected=spec.get('runtime_version_identity',{})
    require(original.get('runtime_version_identity')==expected, 'Reuse package/Python identity differs')
    # A complete state only needs its selected weights for inference. This is
    # deliberately NOT a continuing optimizer resume or a calibration reuse.
    job_dir.mkdir(parents=True,exist_ok=True)
    # The completion summary is a commit marker and must be written LAST. An
    # interrupted import has a persistent plan and may only reuse identical
    # copied bytes, never silently switch to fitting with imported weights.
    files=['best_state.pt','job_identity.json']
    files.extend(n for n in ('native_source_identity.json','constructor_audit.json','native_window_probe.json',
        'resume_audit.json','step_timing.csv','validation_timing.csv','runtime_environment.json',
        'fitting_window_summary.json','best_state_identity.json','training_audit.json',
        'monitor_curve.csv','training_curve.csv','timing_report.json') if (source/n).is_file())
    plan={'fingerprint':spec['fingerprint'],'source_directory':str(source),
          'files':[{ 'path':name,**file_identity(source/name)} for name in files],
          'completion_source_sha256':sha256_file(source/'training_summary.json')}
    plan_path=job_dir/'REUSE_IMPORT_PLAN.json'
    if plan_path.exists():require(load_json(plan_path)==plan,'Interrupted import source/plan changed')
    else:dump_json(plan_path,plan)
    copied=[]
    for name in files:
        src=assert_no_reparse(source/name);dest=assert_no_reparse(job_dir/name)
        if dest.exists():
            require(file_identity(dest)==file_identity(src),'Interrupted import has conflicting bytes: '+name)
            copied.append({'path':name,**file_identity(dest)})
            continue
        token=dest.with_name(dest.name+'.copy_'+uuid.uuid4().hex)
        shutil.copyfile(src,token)
        require(file_identity(token)==file_identity(src),'Reuse copy content mismatch')
        os.rename(token,dest)
        copied.append({'path':name,**file_identity(dest)})
    summary=dict(summary,best_state_path=str(job_dir/'best_state.pt'),reused=True,
                 reuse_kind='EXACT_COMPLETED_FIT_NOT_OPTIMIZER_RESUME')
    audit={'status':'IMPORTED_VERIFIED','source_directory':str(source),
           'fingerprint':spec['fingerprint'],'files':copied,'imported_at':utc_now(),
           'optimizer_resume_claimed':False,'prediction_or_calibration_imported':False}
    dump_json(job_dir/'REUSE_AUDIT.json',audit)
    dump_json(job_dir/'training_summary.json',summary)
    record.update(status='IMPORTED_VERIFIED',destination=str(job_dir))
    return summary
