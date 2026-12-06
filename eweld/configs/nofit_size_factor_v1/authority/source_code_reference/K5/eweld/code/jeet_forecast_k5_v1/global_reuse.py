"""Explicit K3 Global generation -> K5 consumer dependency verification.

Only a selected completed production Global may be imported. No function here
trains a model, imports a K3 local, copies calibration, or reads a TEST bank.
The original generation specification/fingerprint and native runtime remain intact.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import shutil
import time
import uuid

from .common import (MODULE_DIR, ForecastError, assert_no_reparse, atomic_bytes,
    config_dir, dump_json, file_identity, load_json, log, require, retry_io,
    safe_relative, sha256_file, stamp, utc_now)
from .protocol import (MODELS, SEEDS, canonical_digest, content_identity,
    make_job_spec, runtime_version_identity)


K3_EXECUTION_FINGERPRINT='826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94'
K3_CONTRACT_SHA256='22d8c8e6bcffc7c673477300ba08f049b87355118eb9866232e15ac80f1d3cd6'
RUNTIME_SHA256='c27fe40fd5c668a33b556a0f2bd737f7cf6c84eec696fc87523fa9ec81cfc6d6'
CANDIDATES_SHA256='a0db2f6409b39e48b59d08c84b2f1718b2b1f7c5235ba9396b9af0a4c398d61e'
REQUIRED_METADATA=('FORECAST_JOB.json','training_summary.json','job_identity.json',
    'best_state_identity.json','constructor_audit.json','native_source_identity.json',
    'fitting_window_summary.json')
OPTIONAL_METADATA=('native_window_probe.json','runtime_environment.json','training_audit.json',
    'monitor_curve.csv','training_curve.csv','step_timing.csv','validation_timing.csv',
    'timing_report.json','resume_audit.json')
PARTITION_ONLY_KEYS=frozenset({'membership_csv_sha256','membership_assignment_digest',
    'k5_membership_digest','partition_method','cluster_sizes'})


def dependency_evidence_relative(job_id,token=None):
    """Keep native worker evidence below ordinary Windows path limits.

    Full job identity stays readable. Worker filenames already have a timestamp
    and UUID, so an additional long timestamp directory is unnecessary.
    """
    allowed={f'{model}_seed{seed}_global_all' for model in MODELS for seed in SEEDS}
    require(job_id in allowed,'Unexpected Global dependency evidence job name')
    token=uuid.uuid4().hex[:8] if token is None else token
    require(isinstance(token,str) and re.fullmatch(r'[0-9a-f]{8}',token) is not None,
            'Dependency evidence token must be eight lowercase hexadecimal characters')
    return Path('dep')/job_id/token


def _baseline_reference(root):
    reference=load_json(config_dir(root)/'K3_BASELINE_REFERENCE.json')
    require(reference.get('execution_fingerprint')==K3_EXECUTION_FINGERPRINT and
            reference.get('contract_sha256')==K3_CONTRACT_SHA256,
            'K3 baseline reference differs from the Master-accepted execution')
    return reference


def _verified_contract(path):
    require(sha256_file(path)==K3_CONTRACT_SHA256,'Accepted K3 execution contract bytes changed')
    contract=load_json(path)
    require(contract.get('execution_fingerprint')==K3_EXECUTION_FINGERPRINT and
            contract.get('status')=='FROZEN_BEFORE_TEST','Accepted K3 execution identity changed')
    return contract


def accepted_k3_run(root):
    """Return the configured accepted K3 run after contract-byte verification."""
    root=Path(root).resolve();reference=_baseline_reference(root)
    run=assert_no_reparse(safe_relative(root,reference['run_relative_path']))
    _verified_contract(run/'EXECUTION_CONTRACT.json')
    return run


def _candidate(root,job_id):
    path=config_dir(root)/'GLOBAL_REUSE_CANDIDATES.json'
    require(sha256_file(path)==CANDIDATES_SHA256,'Accepted Global candidate records changed')
    candidates=load_json(path)
    rows=[r for r in candidates.get('rows',[]) if r.get('job_id')==job_id]
    require(len(candidates.get('rows',[]))==24 and len(rows)==1,
            'Global candidate list must contain this unique accepted production job')
    return rows[0]


def generation_spec_digest(spec):
    """Original scientific spec hashing policy; exclude only its declared outputs."""
    scientific={k:v for k,v in spec.items() if k not in
        ('fingerprint','scientific_spec_sha256','anchor_state_path','identity_policy')}
    return canonical_digest(scientific)


def compare_global_inputs(original,current,prepared):
    """Partition metadata may differ; actual ordered Global data never may."""
    require(original.get('ordered_ids')==list(prepared.ids)==current.get('ordered_ids'),
            'Global ordered156 channels differ; no dependency import is permitted')
    require(len(prepared.ids)==len(set(prepared.ids))==156,'Global dependency requires fixed156 channels')
    require(original.get('membership_csv_sha256')==prepared.expected['baseline_membership_csv_sha256'],
            'Original Global baseline membership binding changed')
    require(current.get('membership_csv_sha256')==prepared.k5_membership_identity['csv_sha256'],
            'Current consumer input identity must explicitly bind K5 membership')
    old={k:v for k,v in original.items() if k not in PARTITION_ONLY_KEYS}
    new={k:v for k,v in current.items() if k not in PARTITION_ONLY_KEYS}
    require(old==new,'Actual Global TRAIN/MONITOR values, masks, windows, keys, sampling or order differ')
    required={'train','monitor','train_keys','monitor_keys','history','horizon','unit','ordered_ids','sampler_policy'}
    require(required.issubset(old),'Incomplete Global training input identity')
    for field in ('train','monitor','train_keys','monitor_keys'):
        require(isinstance(old[field],str) and len(old[field])==64,'Missing actual Global bank digest: '+field)
    return {'permitted_difference_keys':sorted(PARTITION_ONLY_KEYS),
            'reason':'Only cluster assignment metadata differs; Global consumes the same ordered156 bank.',
            'source_membership_csv_sha256':original['membership_csv_sha256'],
            'consumer_membership_csv_sha256':current['membership_csv_sha256'],
            'actual_nonpartition_identity_equal':True}


def _source_files(root,spec,contract,*,initial_import):
    source=spec['source_semantic_identity']
    require(source==content_identity(contract['source'],'source'),
            'Global source identity differs from the accepted frozen source')
    require(sha256_file(MODULE_DIR/'runtime.py')==RUNTIME_SHA256,
            'K5 native runtime bytes must equal the accepted K3 runtime')
    old_files={r['path']:r for r in source['files']}
    require(len(old_files)==len(source['files'])==21 and old_files['runtime.py']['sha256']==RUNTIME_SHA256,
            'Original Global source set is not the accepted21-file runner')
    verified=[]
    for relative,row in old_files.items():
        if initial_import:
            original=safe_relative(Path(root)/'eweld/code/jeet_forecast_v1',relative)
            require(file_identity(original)=={'sha256':row['sha256'],'bytes':row['bytes']},
                    'Installed original K3 source changed: '+relative)
        if relative=='runtime.py' or relative.startswith('vendor/'):
            current=safe_relative(MODULE_DIR,relative)
            require(file_identity(current)=={'sha256':row['sha256'],'bytes':row['bytes']},
                    'K5 native runtime/vendor dependency changed: '+relative)
            verified.append({'path':relative,**file_identity(current)})
    shared=source.get('shared_operational_source',{}).get('jeet_portable/common.py')
    require(shared is not None and file_identity(Path(root)/'eweld/code/jeet_portable/common.py')==shared,
            'Shared operational source differs from the accepted dependency')
    return verified


def _metadata_bundle(coordinator,entry):
    """Select original K3 source initially, or the self-contained completed import."""
    root=Path(coordinator.root).resolve();_baseline_reference(root)
    destination=assert_no_reparse(Path(entry['job_dir']))
    if coordinator.run_dir is not None:
        require(destination.resolve()==(Path(coordinator.run_dir)/'jobs'/entry['job_id']).resolve(),
                'Global dependency destination is outside its owned K5 job directory')
    imported=(destination/'training_summary.json').is_file() and (destination/'REUSE_AUDIT.json').is_file()
    if imported:
        source=destination
        contract_path=source/'SOURCE_K3_EXECUTION_CONTRACT.json'
        summary_path=source/'GENERATION_TRAINING_SUMMARY.json'
    else:
        source=assert_no_reparse(accepted_k3_run(root)/'jobs'/entry['job_id'])
        contract_path=source.parent.parent/'EXECUTION_CONTRACT.json'
        summary_path=source/'training_summary.json'
    for name in REQUIRED_METADATA:
        path=summary_path if name=='training_summary.json' else source/name
        require(path.is_file(),'Required Global dependency evidence missing: '+str(path))
    require((source/'best_state.pt').is_file(),'Original selected Global binary is missing')
    contract=_verified_contract(contract_path)
    return source,contract_path,summary_path,contract,imported


def _check_import_completion(coordinator,entry,source,spec,original_summary):
    """An existing import is a transaction whose proof and copied bytes stay bound."""
    audit=load_json(source/'REUSE_AUDIT.json')
    contract=getattr(coordinator,'contract',None) or {}
    require(audit.get('status')=='IMPORTED_VERIFIED' and
            audit.get('reuse_kind')=='K3_GLOBAL_DEPENDENCY_IMPORT' and
            audit.get('fingerprint')==spec['fingerprint'] and
            audit.get('consumer_execution_fingerprint')==contract.get('execution_fingerprint') and
            bool(contract.get('execution_fingerprint')),
            'Imported Global does not belong to this frozen K5 consumer')
    proof_path=source/'GLOBAL_DEPENDENCY_PROOF.json';proof=load_json(proof_path)
    require(sha256_file(proof_path)==audit.get('dependency_proof_sha256') and
            proof.get('status')=='PASS' and proof.get('source_generation_fingerprint')==spec['fingerprint'] and
            proof.get('source_execution_fingerprint')==K3_EXECUTION_FINGERPRINT and
            proof.get('source_best_state_sha256')==original_summary['best_state_sha256'] and
            proof.get('current_consumer_execution_fingerprint')==contract['execution_fingerprint'] and
            proof.get('current_consumer_source_fingerprint')==coordinator.source['fingerprint'] and
            proof.get('current_consumer_partition')==coordinator.prepared.k5_membership_identity,
            'Imported dependency proof changed or belongs to different consumer inputs')
    expected_proof={k:v for k,v in proof.items() if k not in
        ('verification_wall_seconds','native_probe_reused_within_this_invocation','verified_at','dependency_proof_fingerprint')}
    require(proof.get('dependency_proof_fingerprint')==canonical_digest(expected_proof)==audit.get('dependency_proof_fingerprint'),
            'Imported dependency proof fingerprint is inconsistent')
    rows=audit.get('files',[]);names=[r['path'] for r in rows]
    required=set(REQUIRED_METADATA)-{'training_summary.json'}
    required.update(('best_state.pt','GENERATION_TRAINING_SUMMARY.json','SOURCE_K3_EXECUTION_CONTRACT.json'))
    require(len(names)==len(set(names)) and required.issubset(names),'Imported generation evidence manifest is incomplete')
    for row in rows:
        require(file_identity(safe_relative(source,row['path']))=={'sha256':row['sha256'],'bytes':row['bytes']},
                'Imported generation evidence bytes changed: '+row['path'])
    summary=load_json(source/'training_summary.json')
    expected=dict(original_summary,reused=True,reuse_kind='K3_GLOBAL_DEPENDENCY_IMPORT',
        timing_origin='historical_K3_generation_not_new_K5_fit',
        k5_consumer_execution_fingerprint=contract['execution_fingerprint'],new_fit_performed=False)
    # Portable transfers change only an operational best-state path. Retain the
    # original summary independently and verify every scientific/timing field.
    require({k:v for k,v in summary.items() if k!='best_state_path'}==
            {k:v for k,v in expected.items() if k!='best_state_path'},
            'Imported completion summary differs from preserved generation and consumer record')
    return summary


def _check_metadata(coordinator,entry,source,contract_path,summary_path,contract,imported):
    require(entry.get('method')=='global' and entry.get('cluster') is None and
            entry.get('model') in MODELS and entry.get('seed') in SEEDS,
            'Dependency import is restricted to the24 production Global states')
    candidate=_candidate(coordinator.root,entry['job_id'])
    spec=load_json(source/'FORECAST_JOB.json');summary=load_json(summary_path)
    identity=load_json(source/'job_identity.json');best=load_json(source/'best_state_identity.json')
    constructor=load_json(source/'constructor_audit.json')
    windows=load_json(source/'fitting_window_summary.json')
    require(spec.get('fingerprint')==generation_spec_digest(spec)==spec.get('scientific_spec_sha256')==candidate['source_job_fingerprint'],
            'Original generation scientific fingerprint changed')
    require(spec.get('job_id')==entry['job_id'] and
            all(spec.get(k)==entry.get(k) for k in ('model','seed','method','cluster')),
            'Global candidate coordinates differ')
    require(spec.get('technical_only') is False and summary.get('technical_only') is False and
            summary.get('status')=='COMPLETE','A technical or incomplete fit cannot supply production Global')
    require(summary.get('fingerprint')==identity.get('fingerprint')==best.get('fingerprint')==spec['fingerprint'],
            'Global generation identities disagree')
    require(summary.get('best_state_sha256')==best.get('sha256')==candidate['recorded_best_sha256'],
            'Selected Global best identity differs from the accepted candidate')
    require(spec.get('ids')==summary.get('ids')==identity.get('ids')==candidate['source_ordered_ids']==contract['ordered_ids']==coordinator.prepared.ids,
            'Global generation ordered channel/customer identity changed')
    require(coordinator.settings['models']==contract['settings']['models'],
            'K5 model settings must exactly retain accepted K3 settings')
    require(contract['preparation_identity']==coordinator.prepared.audit()['input_identities'],
            'Consumer preparation identity changed')
    current=coordinator.input_identity(spec['ids'],technical=False)
    difference=compare_global_inputs(spec['data_semantic_identity'],current,coordinator.prepared)
    for role in ('train','monitor'):
        require(spec['data_semantic_identity'][role]==contract['role_identities']['all'][role],
                'Global role values/masks/windows differ from the accepted frozen contract: '+role)
        require(windows.get(role,{}).get('value_mask_window_digest')==current[role] and
                windows[role].get('keys_digest')==current[role+'_keys'] and windows[role].get('ids')==spec['ids'],
                'Recorded Global fitting bank differs from actual bank: '+role)
    require(windows.get('no_selection_or_test_payload_opened') is True,
            'Global fitting evidence does not establish TRAIN/MONITOR-only scope')
    versions=runtime_version_identity(coordinator.runtime)
    require(versions==spec['runtime_version_identity']==contract['runtime_version_identity'],
            'Current Python/package versions differ from the accepted Global dependency')
    require(identity.get('runtime_versions') and all(coordinator.runtime.get(k)==v for k,v in identity['runtime_versions'].items()),
            'Actual runtime observation differs from the generation runtime identity')
    # Rebuild every model/fit/data setting with the unchanged original data and
    # source identity. Only the separate consumer partition/source identity differs.
    expected=make_job_spec(coordinator.settings,spec['model'],spec['seed'],'global',None,
        spec['ids'],spec['data_semantic_identity'],spec['source_semantic_identity'],coordinator.runtime)
    require(expected==spec,'Reconstructed Global model/fit/data specification differs')
    source_files=_source_files(coordinator.root,spec,contract,initial_import=not imported)
    from . import runtime
    _,fit=runtime.effective_fit_config(MODULE_DIR/'vendor/jeet_original',spec)
    require(summary.get('fit_contract')==identity.get('fit_contract')==constructor.get('fit_contract')==fit,
            'Native constructor/scaler/fit contract differs from the selected Global')
    require(identity.get('runtime_adapter_sha256')==RUNTIME_SHA256 and
            identity.get('backend_version')==runtime.BACKEND_VERSION,
            'Global native runtime lineage changed')
    require(identity.get('source_builder_sha256')==sha256_file(MODULE_DIR/'vendor/jeet_original'/runtime.SOURCE_MODEL_PATH),
            'Global model builder lineage changed')
    helpers={name:sha256_file(MODULE_DIR/'vendor/jeet_original'/name) for name in
             (runtime.SOURCE_MODEL_PATH,runtime.SOURCE_WORKER_PATH,runtime.SOURCE_LIBRARY_PATH)}
    require(identity.get('source_helper_sha256')==helpers,'Global native helper source changed')
    require(all(identity.get(k)==spec[k] for k in ('model','method','seed','history','horizon')),
            'Native generation identity coordinates differ')
    require(summary.get('best_state_restored') is True and summary.get('stop_reason') in
            ('max_steps','native_monitor_early_stopping'),'Selected Global best-state completion evidence is missing')
    a,b,cap=summary.get('best_step'),summary.get('end_step'),spec['max_steps']
    require(all(isinstance(v,int) and not isinstance(v,bool) for v in (a,b,cap)) and 0<a<=b<=cap,
            'Invalid Global best/end/cap evidence')
    require(summary.get('stop_reason')!='max_steps' or b==cap,'Global cap stopping evidence differs')
    require(summary.get('stop_reason')!='native_monitor_early_stopping' or b<cap,'Global early-stop evidence differs')
    loss=summary.get('best_monitor_loss')
    require(isinstance(loss,(int,float)) and not isinstance(loss,bool) and math.isfinite(loss),
            'Global best MONITOR loss is nonfinite or missing')
    if summary.get('resumed_from_full_checkpoint'):
        require(summary.get('resume_audit',{}).get('full_state_qualification',{}).get('status')=='PASS',
                'Global claimed checkpoint resume lacks full-state qualification')
    return spec,summary,identity,current,difference,source_files


def _current_native_files_match(report):
    files=report.get('actual_native_module_files',[])
    return bool(files) and all(file_identity(row['absolute_path'])=={'sha256':row['sha256'],'bytes':row['bytes']}
                               for row in files)


def verify_global_dependency(coordinator,entry,check_binary=True):
    """Check-only: actual bank, byte and native-state checks; never import or fit.

    Binary verification cannot be disabled to qualify a dependency. The parameter
    remains explicit so accidental metadata-only callers are rejected.
    """
    require(check_binary is True,'A production Global dependency requires actual binary verification')
    started=time.monotonic()
    source,contract_path,summary_path,contract,imported=_metadata_bundle(coordinator,entry)
    spec,summary,identity,current,difference,source_files=_check_metadata(
        coordinator,entry,source,contract_path,summary_path,contract,imported)
    if imported:_check_import_completion(coordinator,entry,source,spec,summary)
    binary=file_identity(source/'best_state.pt')
    require(binary['sha256']==summary['best_state_sha256'],'Actual selected Global binary SHA256 mismatch')
    files={name:file_identity(summary_path if name=='training_summary.json' else source/name)
           for name in REQUIRED_METADATA}
    cache_key=canonical_digest({'job_id':entry['job_id'],'binary':binary,'metadata':files,
        'current_inputs':current,'runtime':runtime_version_identity(coordinator.runtime),
        'native_runtime_and_vendor':source_files,'consumer_source':getattr(coordinator,'source',{}).get('fingerprint')})
    cache=getattr(coordinator,'_global_native_dependency_cache',None)
    if cache is None:
        cache={};coordinator._global_native_dependency_cache=cache
    native=cache.get(cache_key)
    cached=bool(native is not None and _current_native_files_match(native))
    if not cached:
        from .coordinator import worker_call
        evidence=Path(coordinator.execution_dir)/dependency_evidence_relative(entry['job_id'])
        log('VERIFY Global native constructor/state '+entry['job_id']+' | no fit/prediction')
        native=worker_call(coordinator.root,evidence,'verify_global_native',spec=spec,
            source_job_directory=str(source),output_directory=str(evidence/'native'))
        require(native.get('status')=='PASS' and native.get('generation_fingerprint')==spec['fingerprint'] and
                native.get('best_state_sha256')==binary['sha256'] and
                native.get('strict_state_restore_exact') is True and
                native.get('native_source_identity_equal') is True and _current_native_files_match(native),
                'Actual Global native constructor/state dependency verification failed')
        cache[cache_key]=native
    consumer=getattr(coordinator,'contract',None) or {}
    proof={'schema':'JEET_EWELD_K5_GLOBAL_DEPENDENCY_PROOF_V1','status':'PASS',
        'job_id':entry['job_id'],'source_generation_fingerprint':spec['fingerprint'],
        'source_execution_fingerprint':K3_EXECUTION_FINGERPRINT,
        'source_execution_contract_sha256':K3_CONTRACT_SHA256,
        'source_best_state_sha256':binary['sha256'],'source_best_state_bytes':binary['bytes'],
        'current_consumer_execution_fingerprint':consumer.get('execution_fingerprint'),
        'current_consumer_draft_fingerprint':coordinator.draft_fingerprint,
        'current_consumer_source_fingerprint':coordinator.source['fingerprint'],
        'current_consumer_partition':coordinator.prepared.k5_membership_identity,
        'current_train_monitor_identity':current,
        'source_train_monitor_identity':spec['data_semantic_identity'],
        'membership_difference_justification':difference,
        'actual_runtime_version_identity':runtime_version_identity(coordinator.runtime),
        'runtime_and_vendor_files_verified':source_files,'generation_metadata_files':files,
        'native_verification':native,'actual_binary_rehashed':True,
        'actual_TRAIN_MONITOR_reconsumed':True,
        'original_generation_fingerprint_preserved':True,
        'new_fit_performed':False,'new_prediction_performed':False,
        'test_bank_opened':False,'prediction_or_calibration_imported':False,
        'checks':['accepted_candidate','generation_fingerprint','ordered156','TRAIN_MONITOR_values_masks_windows_keys',
            'model_settings','native_fit_contract','runtime_versions','runtime_vendor_bytes',
            'best_binary_sha256','native_constructor_and_source','strict_best_tensor_restore'],
        'verification_wall_seconds':round(time.monotonic()-started,6),
        'native_probe_reused_within_this_invocation':cached,'verified_at':utc_now()}
    scientific={k:v for k,v in proof.items() if k not in
        ('verification_wall_seconds','native_probe_reused_within_this_invocation','verified_at')}
    proof['dependency_proof_fingerprint']=canonical_digest(scientific)
    return proof


def expected_global_spec(coordinator,entry):
    """Return the original spec only after rechecking current consumer dependencies."""
    verify_global_dependency(coordinator,entry)
    source,_,_,_,_=_metadata_bundle(coordinator,entry)
    return load_json(source/'FORECAST_JOB.json')


def _copy_identical(src,destination):
    src=assert_no_reparse(src);destination=assert_no_reparse(destination)
    expected=file_identity(src)
    if destination.exists():
        require(file_identity(destination)==expected,'Interrupted import has conflicting bytes: '+str(destination))
        return expected
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.name+'.copy_'+uuid.uuid4().hex)
    retry_io(lambda:shutil.copyfile(src,temporary))
    require(file_identity(temporary)==expected,'Global dependency copy bytes mismatch')
    retry_io(lambda:temporary.rename(destination))
    require(file_identity(destination)==expected,'Global dependency final bytes mismatch')
    return expected


def import_global_dependency(coordinator,entry):
    """Import a verified completed Global; completion summary is written last."""
    require(coordinator.run_dir is not None and getattr(coordinator,'contract',None),
            'Production Global import requires the separate frozen K5 consumer contract')
    destination=assert_no_reparse(Path(entry['job_dir']))
    proof=verify_global_dependency(coordinator,entry)
    source,contract_path,summary_path,contract,imported=_metadata_bundle(coordinator,entry)
    if imported:
        audit=load_json(destination/'REUSE_AUDIT.json')
        require(audit.get('status')=='IMPORTED_VERIFIED' and
                audit.get('consumer_execution_fingerprint')==coordinator.contract['execution_fingerprint'],
                'Imported Global belongs to another K5 consumer execution')
        original_proof=load_json(destination/'GLOBAL_DEPENDENCY_PROOF.json')
        require(sha256_file(destination/'GLOBAL_DEPENDENCY_PROOF.json')==audit.get('dependency_proof_sha256') and
                original_proof.get('source_generation_fingerprint')==proof['source_generation_fingerprint'],
                'Imported dependency proof changed')
        for row in audit.get('files',[]):
            require(file_identity(safe_relative(destination,row['path']))=={'sha256':row['sha256'],'bytes':row['bytes']},
                    'Imported generation evidence changed: '+row['path'])
        summary=load_json(destination/'training_summary.json')
        require(summary.get('fingerprint')==proof['source_generation_fingerprint'] and
                summary.get('best_state_sha256')==proof['source_best_state_sha256'] and
                summary.get('reused') is True,'Imported completion marker changed')
        return dict(summary,best_state_path=str(destination/'best_state.pt'))
    require(not (destination/'training_summary.json').exists(),
            'A completion exists without a verified dependency import; preserve and inspect it')
    require(not (destination/'checkpoints').exists(),
            'A production Global checkpoint exists here; automatic Global retraining/import-overwrite is forbidden')
    spec=load_json(source/'FORECAST_JOB.json');original_summary=load_json(summary_path)
    sources={name:source/name for name in REQUIRED_METADATA if name!='training_summary.json'}
    sources.update({'best_state.pt':source/'best_state.pt','GENERATION_TRAINING_SUMMARY.json':summary_path,
                    'SOURCE_K3_EXECUTION_CONTRACT.json':contract_path})
    sources.update({name:source/name for name in OPTIONAL_METADATA if (source/name).is_file()})
    plan={'schema':'JEET_EWELD_K5_GLOBAL_IMPORT_PLAN_V1','source_generation_fingerprint':spec['fingerprint'],
        'consumer_execution_fingerprint':coordinator.contract['execution_fingerprint'],
        'source_run_relative_path':_baseline_reference(coordinator.root)['run_relative_path'],
        'files':[{'path':name,**file_identity(path)} for name,path in sorted(sources.items())]}
    destination.mkdir(parents=True,exist_ok=True)
    plan_path=destination/'REUSE_IMPORT_PLAN.json'
    if plan_path.exists():require(load_json(plan_path)==plan,'Interrupted Global import plan differs')
    else:dump_json(plan_path,plan)
    copied=[]
    for name,path in sorted(sources.items()):
        copied.append({'path':name,**_copy_identical(path,destination/name)})
    dump_json(destination/'GLOBAL_DEPENDENCY_PROOF.json',proof)
    audit={'schema':'JEET_EWELD_K5_GLOBAL_REUSE_AUDIT_V1','status':'IMPORTED_VERIFIED',
        'reuse_kind':'K3_GLOBAL_DEPENDENCY_IMPORT','fingerprint':spec['fingerprint'],
        'source_execution_fingerprint':K3_EXECUTION_FINGERPRINT,
        'consumer_execution_fingerprint':coordinator.contract['execution_fingerprint'],
        'source_directory':str(source),'files':copied,
        'dependency_proof_sha256':sha256_file(destination/'GLOBAL_DEPENDENCY_PROOF.json'),
        'dependency_proof_fingerprint':proof['dependency_proof_fingerprint'],
        'historical_training_wall_seconds':original_summary.get('cumulative_wall_seconds',original_summary.get('wall_seconds')),
        'reuse_verification_wall_seconds':proof['verification_wall_seconds'],
        'new_fit_performed':False,'optimizer_resume_claimed':False,
        'prediction_or_calibration_imported':False,'test_bank_opened':False,'imported_at':utc_now()}
    dump_json(destination/'REUSE_AUDIT.json',audit)
    summary=dict(original_summary,best_state_path=str(destination/'best_state.pt'),reused=True,
        reuse_kind='K3_GLOBAL_DEPENDENCY_IMPORT',timing_origin='historical_K3_generation_not_new_K5_fit',
        k5_consumer_execution_fingerprint=coordinator.contract['execution_fingerprint'],new_fit_performed=False)
    dump_json(destination/'training_summary.json',summary)
    return summary


def verify_native_global(spec,source_job_directory,output_directory,source_root):
    """Worker-only actual native constructor/source/tensor check; zero fit/forecast."""
    from . import runtime
    import torch
    job=Path(source_job_directory);out=Path(output_directory);out.mkdir(parents=True,exist_ok=True)
    source_root=Path(source_root)
    summary_path=job/'GENERATION_TRAINING_SUMMARY.json' if (job/'GENERATION_TRAINING_SUMMARY.json').is_file() else job/'training_summary.json'
    summary=load_json(summary_path);identity=load_json(job/'job_identity.json')
    constructor_record=load_json(job/'constructor_audit.json')
    actual_runtime=runtime.require_training_runtime()
    require(all(actual_runtime.get(k)==v for k,v in identity['runtime_versions'].items()),
            'Native worker runtime differs from fitted Global')
    require(sha256_file(Path(runtime.__file__))==RUNTIME_SHA256==identity['runtime_adapter_sha256'],
            'Native worker runtime bytes changed')
    cfg,fit=runtime.effective_fit_config(source_root,spec)
    require(fit==summary['fit_contract']==identity['fit_contract']==constructor_record['fit_contract'],
            'Native worker fit contract differs')
    source,_=runtime._load_source_helpers(source_root)
    source.set_seed(spec['seed'])
    model,constructed=source.build_model(cfg,spec['model'],504,spec['seed'],fit['max_steps'],156,[],
                                         'dependency_check_only_'+spec['model'])
    require(all(constructor_record.get(k)==v for k,v in constructed.items()),
            'Actual native model constructor differs from the saved constructor audit')
    require(not getattr(model,'start_padding_enabled',False) and
            not getattr(model,'hist_exog_list',None) and not getattr(model,'futr_exog_list',None) and
            not getattr(model,'stat_exog_list',None),'Native model history/exogenous settings changed')
    require(str(getattr(model,'scaler_type',cfg['scaler_type']))=='robust' and
            type(model.loss).__name__==type(model.valid_loss).__name__=='MAE',
            'Native scaler/loss changed')
    runtime._write_native_sources(model,out)
    actual_native=load_json(out/'native_source_identity.json')
    require(actual_native==load_json(job/'native_source_identity.json'),
            'Actual installed native model/normalizer/window/optimizer source differs')
    module_objects=[type(model),type(model.scaler),type(model.loss),type(model.valid_loss)]
    module_objects.extend(getattr(type(model),name,None) for name in (
        '_create_windows','_sample_windows','_normalization','_parse_windows','_compute_valid_loss',
        'forward','training_step','validation_step','on_validation_epoch_end','configure_optimizers'))
    paths=set()
    for obj in module_objects:
        if obj is not None:
            path=inspect.getsourcefile(obj)
            if path:paths.add(Path(path).resolve())
    native_files=[{'absolute_path':str(path),**file_identity(path)} for path in sorted(paths)]
    best_path=job/'best_state.pt';best_hash=sha256_file(best_path)
    require(best_hash==summary['best_state_sha256'],'Native probe best binary SHA mismatch')
    state=runtime._torch_load(torch,best_path,map_location='cpu',weights_only=True)
    expected=model.state_dict()
    require(set(state)==set(expected),'Global selected state keys differ from actual constructor')
    for name,tensor in state.items():
        require(torch.is_tensor(tensor) and tensor.shape==expected[name].shape and tensor.dtype==expected[name].dtype,
                'Global selected state shape/dtype mismatch: '+name)
        require(not tensor.is_floating_point() or bool(torch.isfinite(tensor).all()),
                'Global selected state contains nonfinite values: '+name)
    model.load_state_dict(state,strict=True)
    require(all(torch.equal(value.detach().cpu(),state[name]) for name,value in model.state_dict().items()),
            'Global selected state strict restore changed tensor content')
    report={'schema':'JEET_EWELD_K5_NATIVE_GLOBAL_VERIFY_V1','status':'PASS',
        'generation_fingerprint':spec['fingerprint'],'best_state_sha256':best_hash,
        'strict_state_restore_exact':True,'native_source_identity_equal':True,
        'constructor_equal':True,'fit_contract_equal':True,'runtime_sha256':RUNTIME_SHA256,
        'actual_runtime_version_identity':runtime_version_identity(actual_runtime),
        'actual_native_module_files':native_files,'native_source_identity':actual_native,
        'state_tensors_verified':len(state),'new_fit_count':0,'new_predict_count':0,
        'state_restore_device':'cpu','test_bank_opened':False}
    dump_json(out/'NATIVE_GLOBAL_DEPENDENCY_REPORT.json',report)
    del model,state
    return report
