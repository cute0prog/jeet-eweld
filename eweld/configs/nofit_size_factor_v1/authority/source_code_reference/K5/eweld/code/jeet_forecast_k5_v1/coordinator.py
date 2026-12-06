"""Auditable stage orchestration. Native training runs only in isolated workers.

The parent never imports Torch and never treats worker exit alone as completion.
TRAIN/DEV commands use a sealed reader; only evaluate() constructs a TEST reader.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

from .common import (MODELS, SEEDS, MODULE_DIR, ForecastError, assert_no_reparse,
    config_dir, dump_json, file_identity, fingerprint, immutable_record, load_json,
    log, require, safe_relative, safe_revision, sha256_file, source_manifest,
    stamp, utc_now, verify_original_sources, write_csv)
from .data import PreparedInputs
from .predictions import bank_status
from .protocol import (canonical_digest, content_identity, default_settings, job_id,
                       job_plan, make_job_spec, runtime_version_identity, validate_settings)
from .reuse import inventory

AREA = 'eweld/results/forecast_spectral_k5_v1'
GOOD_FITS = {'COMPLETE','REUSED_VERIFIED','IMPORTED_VERIFIED','STRUCTURAL_GLOBAL_FALLBACK'}


def test_release_eligibility(entries, calibration):
    """Require the actual model/seed/local coordinates, not counts alone."""
    eligible=[];reasons={}
    seed_contract=(tuple(calibration.get('expected_seeds',[]))==SEEDS and
                   calibration.get('technical_only') is False)
    for model in MODELS:
        subset=[e for e in entries.values() if e.get('model')==model]
        expected={job_id(model,s,'global',None) for s in SEEDS}
        expected.update(job_id(model,s,m,c) for s in SEEDS for m in ('scratch','full_ft','l2sp') for c in range(5))
        fits=(len(subset)==48 and {e.get('job_id') for e in subset}==expected and
              all(e.get('status') in GOOD_FITS for e in subset))
        cells=[c for c in calibration.get('cells',[]) if c.get('model')==model]
        coordinates={(c.get('method'),c.get('cluster')) for c in cells}
        cal_ok=(seed_contract and len(cells)==10 and
                coordinates=={(m,c) for m in ('full_ft','l2sp') for c in range(5)} and
                all(tuple(c.get('expected_seeds',[]))==SEEDS and
                    c.get('status') in ('COMPLETE','STRUCTURAL_GLOBAL_FALLBACK') for c in cells))
        if fits and cal_ok:eligible.append(model)
        else:reasons[model]={'all48_coordinates_and_states_complete':fits,
                            'ten_distinct_three_seed_DEV_cells_complete':cal_ok}
    return eligible,reasons


def save_once(path, value):
    path=Path(path)
    if path.is_file():
        require(load_json(path)==value, 'Immutable record differs: '+str(path))
    else:
        dump_json(path,value)


def worker_call(root, evidence_dir, kind, **payload):
    """Launch our own child, stream its log, preserve native code and response."""
    root=Path(root); evidence_dir=Path(evidence_dir)
    evidence_dir.mkdir(parents=True,exist_ok=True)
    token=stamp()+'_'+uuid.uuid4().hex[:8]
    request=evidence_dir/(kind+'_'+token+'_request.json')
    response=evidence_dir/(kind+'_'+token+'_response.json')
    console=evidence_dir/(kind+'_'+token+'_console.txt')
    dump_json(request,dict(root=str(root),kind=kind,**payload))
    cmd=[sys.executable,'-B','-u','-m','jeet_forecast_k5_v1.worker',
         '--request',str(request),'--response',str(response)]
    env=dict(os.environ,PYTHONPATH=str(root/'eweld/code'),PYTHONUTF8='1',
             PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    threads=str(payload.get('spec',payload.get('settings',{})).get('cpu_threads',4))
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[name]=threads
    started=time.monotonic(); pos=0; last=started
    flags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0
    child=None
    with console.open('wb') as output:
        try:
            child=subprocess.Popen(cmd,cwd=root/'eweld/code',env=env,stdout=output,
                stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=flags)
            while child.poll() is None:
                time.sleep(.3)
                if time.monotonic()-last>=10:
                    output.flush()
                    with console.open('rb') as reader:
                        reader.seek(pos);new=reader.read();pos=reader.tell()
                    if new:print(new.decode('utf-8',errors='replace'),end='',flush=True)
                    log(f"WORKER {kind} {payload.get('spec',{}).get('job_id','')} elapsed={time.monotonic()-started:.1f}s")
                    last=time.monotonic()
            code=child.returncode
        except KeyboardInterrupt:
            if child is not None and child.poll() is None:
                try:
                    if os.name=='nt': child.send_signal(signal.CTRL_BREAK_EVENT)
                    else: child.send_signal(signal.SIGINT)
                    child.wait(timeout=15)
                except (subprocess.TimeoutExpired,OSError):
                    child.terminate()
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
            immutable_record(evidence_dir,'INTERRUPTED',{'kind':kind,'request':request.name,
                'child_pid':None if child is None else child.pid,'at':utc_now(),
                'action':'Only this launcher child was signalled; committed checkpoints are preserved.'})
            raise
    with console.open('rb') as reader:
        reader.seek(pos);new=reader.read()
    if new:print(new.decode('utf-8',errors='replace'),end='',flush=True)
    record=load_json(response) if response.is_file() else {}
    immutable_record(evidence_dir,'WORKER_TIMING',{
        'kind':kind,'job_id':payload.get('spec',{}).get('job_id'),
        'technical_only':bool(payload.get('spec',{}).get('technical_only',False)),
        'elapsed_wall_seconds':time.monotonic()-started,'native_exit_code':code,
        'scope':'This worker invocation, including interpreter startup; not exclusive GPU time',
        'at':utc_now()})
    if code!=0 or record.get('worker_status')!='COMPLETE':
        error=record.get('error') or record.get('result',{}).get('error') or 'No successful worker response; inspect native console.'
        raise ForecastError(f'{kind} worker failed, native_exit={code}: {error}; log={console}')
    result=record['result']
    if result.get('status') in ('FAILED','INCOMPLETE'):
        raise ForecastError(f'{kind} returned {result.get("status")}: {console}')
    return result


class Coordinator:
    def __init__(self, root, revision='main_v1', *, reuse_root=None, readonly=False):
        require(not reuse_root, 'K5 imports only the pinned accepted K3 Global24 dependency. Use Resume for this K5 run; external local-fit reuse is not enabled.')
        self.root=assert_no_reparse(Path(root).resolve());self.revision=safe_revision(revision)
        self.area=assert_no_reparse(self.root/AREA)
        if not readonly:self.area.mkdir(parents=True,exist_ok=True)
        self.prepared=PreparedInputs(self.root,allow_test=False)
        self.authority=self.prepared.authority
        original=verify_original_sources(self.root)
        self.source=source_manifest()
        # Shared operational code is used, not copied/overwritten. Its bytes are
        # bound so moving computers cannot silently switch its behavior.
        shared=self.root/'eweld/code/jeet_portable/common.py'
        self.source['shared_operational_source']={'jeet_portable/common.py':file_identity(shared)}
        self.source['original_source_manifest_sha256']=sha256_file(config_dir(root)/'ORIGINAL_SOURCE_MANIFEST.json')
        self.source['authority_sha256']={p.name:sha256_file(p) for p in sorted((config_dir(root)/'authority').glob('*.json'))}
        self.source['fingerprint']=fingerprint({k:v for k,v in self.source.items() if k!='fingerprint'})
        template=load_json(config_dir(root)/'EXECUTION_CONTRACT_TEMPLATE.json')
        self.override=self.root/'.local'/('FORECAST_SPECTRAL_K5_SETTINGS_'+self.revision+'.json')
        self.base_settings=validate_settings(load_json(self.override) if self.override.is_file() else template)
        self.draft_fingerprint=canonical_digest({'settings':self.base_settings,'source':self.source,
            'preparation_identity':self.prepared.audit()['input_identities'],
            'k5_membership':self.prepared.k5_membership_identity})
        self.technical=self.area/'technical'/(self.revision+'_'+self.draft_fingerprint[:20])
        if not readonly:self.technical.mkdir(parents=True,exist_ok=True)
        self.run_dir=None;self.contract=None;self.settings=None;self.runtime=None
        self.banks={};self.reuse=None
        self.pointer=self.root/'.local/FORECAST_SPECTRAL_K5_CURRENT.json'
        self.revision_pointer=self.area/('FROZEN_'+self.revision+'.json')
        if self.revision_pointer.is_file():
            ptr=load_json(self.revision_pointer)
            run=safe_relative(self.root,ptr['run_relative_path'])
            frozen=load_json(run/'EXECUTION_CONTRACT.json')
            require(frozen['draft_fingerprint']==self.draft_fingerprint,
                'This revision is already frozen with other source/settings/input identities. Preserve it and use a new -Revision.')
            require(sha256_file(run/'EXECUTION_CONTRACT.json')==ptr['contract_sha256'], 'Frozen execution contract bytes changed')
            self.run_dir=run;self.contract=frozen;self.settings=validate_settings(frozen['settings'],frozen=True)
            self.runtime=frozen['runtime_observation']
        if not readonly:self.event('OPEN',{'revision':self.revision,'draft_fingerprint':self.draft_fingerprint})

    @property
    def execution_dir(self):return self.run_dir or self.technical

    def event(self,action,details=None):
        return immutable_record(self.execution_dir/'events',action,{'action':action,'at':utc_now(),**(details or {})})

    def measured_stage(self,phase,operation):
        start=time.monotonic();status='FAILED_OR_INTERRUPTED'
        try:
            result=operation();status=result.get('status','RETURNED') if isinstance(result,dict) else 'RETURNED'
            return result
        finally:
            immutable_record(self.execution_dir/'events','COMMAND_PHASE_TIMING',{
                'phase':phase,'record_type':'stage','status':status,
                'elapsed_wall_seconds':time.monotonic()-start,
                'includes_nested_worker_operations':True,'exclusive_GPU_measurement':False,
                'do_not_add_to_overlapping_command_or_worker_totals':True,'at':utc_now()})

    def input_identity(self,ids,technical=False):
        train=self.bank(ids,'train');monitor=self.bank(ids,'monitor',7 if technical else None)
        return {'train':train.digest,'monitor':monitor.digest,'train_keys':train.keys_digest,
            'monitor_keys':monitor.keys_digest,'membership_csv_sha256':self.prepared.k5_membership_identity['csv_sha256'],
            'membership_assignment_digest':self.prepared.k5_membership_identity['assignment_digest'],
            'history':504,'horizon':24,'unit':'kWh','ordered_ids':list(ids),
            'sampler_policy':self.base_settings['sampling_policy']}

    def bank(self,ids,role,first_days=None,*,test_reader=None):
        require(role!='test' or test_reader is not None, 'Pretest coordinator cannot open TEST banks')
        key=(tuple(ids),role,first_days)
        if key not in self.banks:
            log(f'CHECK CONSUMED {role} data/masks/windows: members={len(ids)}, days={first_days or "all"}')
            reader=test_reader if role=='test' else self.prepared
            self.banks[key]=reader.bank(ids,role,first_days=first_days)
        return self.banks[key]

    def resolved(self,*,refresh=False):
        evidence=self.technical/'RUNTIME_AND_SETTINGS.json'
        if refresh or not evidence.is_file():
            observed=worker_call(self.root,self.technical/'worker_evidence','runtime')
            runtime_version_identity(observed)
            settings=copy.deepcopy(self.base_settings)
            if settings['device']=='auto':settings['device']='gpu' if observed.get('cuda_available') else 'cpu'
            require(settings['device']!='gpu' or observed.get('cuda_available'),'Configured GPU is unavailable')
            settings=validate_settings(settings)
            result={'draft_fingerprint':self.draft_fingerprint,'settings':settings,
                    'runtime':observed,'recorded_at':utc_now(),
                    'device_resolution':'recorded before freeze; no in-flight device substitution'}
            if evidence.is_file():
                old=load_json(evidence)
                require(runtime_version_identity(old['runtime'])==runtime_version_identity(observed),
                        'Runtime packages changed within technical evidence; start a new revision')
                require(old['settings']==settings,'Resolved device/settings changed within this revision')
                immutable_record(self.technical/'runtime_observations','RUNTIME',result)
            else:dump_json(evidence,result)
        else:result=load_json(evidence)
        require(result['draft_fingerprint']==self.draft_fingerprint,'Technical settings identity changed')
        if self.contract:
            require(runtime_version_identity(result['runtime'])==self.contract['runtime_version_identity'],
                    'Frozen package/Python identity differs from local runtime')
            require(result['settings']==self.settings,'Frozen execution policy differs')
        self.settings=result['settings'];self.runtime=result['runtime']
        return result

    def inspect(self):
        resolved=self.resolved(refresh=True)
        prior=self.technical/'REUSE_REGISTER.json'
        register=self.reuse or (load_json(prior) if prior.is_file() else inventory(None))
        dump_json(self.technical/'REUSE_REGISTER.json',register)
        save_once(self.technical/'SOURCE_MANIFEST.json',self.source)
        from .global_reuse import verify_global_dependency
        dependency_rows=[]
        for model in MODELS:
            for seed in SEEDS:
                name=job_id(model,seed,'global',None)
                jobdir=(self.run_dir/'jobs'/name if self.run_dir else self.technical/'dependency_checks'/name)
                entry={'job_id':name,'model':model,'seed':seed,'method':'global','cluster':None,
                       'job_dir':str(jobdir),'spec':None,'status':'MISSING','summary':None}
                try:
                    proof=verify_global_dependency(self,entry,check_binary=True)
                    dependency_rows.append({'job_id':name,'status':'DEPENDENCY_VERIFIED',
                        'proof':proof,'imported_into_K5':(jobdir/'REUSE_AUDIT.json').is_file()})
                    log('GLOBAL DEPENDENCY VERIFIED '+name)
                except KeyboardInterrupt:raise
                except Exception as exc:
                    dependency_rows.append({'job_id':name,'status':'FAILED','error_type':type(exc).__name__,
                        'error':str(exc),'imported_into_K5':False})
                    log('GLOBAL DEPENDENCY FAILED '+name+': '+str(exc))
        verified=sum(x['status']=='DEPENDENCY_VERIFIED' for x in dependency_rows)
        dump_json(self.technical/'GLOBAL_DEPENDENCY_CHECKS.json',{
            'status':'PASS' if verified==24 else 'PARTIAL','candidates':24,'verified_on_this_PC':verified,
            'rows':dependency_rows,'test_arrays_opened':False,'at':utc_now()})
        report={'status':'PLAN_PREPARED' if verified==24 else 'PARTIAL','fixed_partition':'stored Spectral K5 seed42',
            'sizes':[len(self.prepared.ids_by_cluster[c]) for c in range(5)],
            'minimum20':'WARNING_ONLY_NO_HARD_GATE','planned_logical_states':384,
            'global_dependency_candidates':24,'global_dependencies_verified_on_this_PC':verified,
            'actual_imported_into_K5':sum(x['imported_into_K5'] for x in dependency_rows),
            'planned_new_local_fits':360,'calibration_cells':80,'summary_seed_cluster_rows':[64,192,320],
            'input':self.prepared.audit(),'runtime':resolved,'source':self.source,
            'raw_repreparation':False,'test_value_access':False,'historical_B3_B4_preserved':True,
            'standalone_B5_required':False,'scope':'POST_HOC_EXTERNAL_EXTENSION_2021_ALREADY_OBSERVED',
            'cost_status':'Shape48 and separately counted technical Smoke32 before Freeze',
            'runtime_plan_hours_training_only':8.105092,'recorded_at':utc_now()}
        write_csv(self.technical/'PLANNED_JOB_REGISTER.csv',job_plan(self.base_settings))
        dump_json(self.technical/'INSPECT.json',report)
        log('PLAN: fixed156 / stored K5=41,41,36,18,20; Global24 + new local360; dependency verified='+str(verified))
        return report

    def validate(self):
        """Self-contained technical acceptance; never opens TEST or runs production."""
        inspected=self.measured_stage('inspect',self.inspect)
        tests=worker_call(self.root,self.technical/'selftest','selftest',output_directory=str(self.technical/'selftest'))
        require(tests.get('status')=='PASS','K5 synthetic selftest did not pass')
        shape=self.measured_stage('shape',self.shape)
        smoke=self.measured_stage('smoke',self.smoke)
        report={'status':'COMPLETE' if inspected.get('status')=='PLAN_PREPARED' and
                shape.get('status')=='PASS' and smoke.get('status')=='COMPLETE' else 'PARTIAL',
                'production_training_performed':False,'technical_paths':32,'shape_records':48,
                'Global_dependency_status':inspected.get('status'),
                'selftest':tests,'shape_status':shape.get('status'),'smoke':smoke,
                'test_arrays_opened':False,'at':utc_now()}
        dump_json(self.technical/'VALIDATION_STATUS.json',report)
        return report

    def shape(self):
        self.resolved(refresh=True)
        record=self.technical/'SHAPE_ACCEPTED.json'
        if record.is_file():
            old=load_json(record);path=self.technical/'shape/SHAPE_TRANSFER_REPORT.json'
            require(old['draft_fingerprint']==self.draft_fingerprint and
                    old['report_sha256']==sha256_file(path),'Shape evidence identity changed')
            report=load_json(path)
            require(report['status']=='PASS','Shape report is not PASS')
            log('SHAPE reused verified evidence for all eight models and all fixed dimensions.')
            return report
        report=worker_call(self.root,self.technical/'worker_evidence','shape',
            settings=self.settings,ids_by_cluster=self.prepared.ids_by_cluster,
            output_directory=str(self.technical/'shape'))
        require(report.get('status')=='PASS' and len(report.get('records',[]))==48,
                'All eight Global/local shape and transfer paths must be checked')
        save_once(record,{'draft_fingerprint':self.draft_fingerprint,
            'report_sha256':sha256_file(self.technical/'shape/SHAPE_TRANSFER_REPORT.json')})
        return report

    def entries(self,*,technical=False):
        directory=self.technical if technical else self.run_dir
        require(directory is not None,'No frozen execution exists; run Shape, Smoke and Freeze first')
        rows=job_plan(self.settings or self.base_settings)
        if technical:rows=[r for r in rows if r['seed']==42 and (r['method']=='global' or r['cluster']==0)]
        result={}
        for row in rows:
            name=row['job_id'];jobdir=directory/'jobs'/name
            spec=None;spec_error=None
            if (jobdir/'FORECAST_JOB.json').is_file():
                try:spec=load_json(jobdir/'FORECAST_JOB.json')
                except Exception as exc:spec_error=str(exc)
            result[name]={**row,'spec':spec,'summary':None,'status':'MISSING','job_dir':str(jobdir),'predictions':{}}
            entry=result[name]
            try:
                require(spec_error is None,'Unreadable stored job specification: '+str(spec_error))
                if spec:
                    require(spec.get('job_id')==name,'Stored job name differs from planned path')
                    for filename in ('training_summary.json','STRUCTURAL_FALLBACK.json'):
                        if (jobdir/filename).is_file():
                            summary=load_json(jobdir/filename)
                            require(summary.get('fingerprint')==spec['fingerprint'],'Completion identity differs: '+name)
                            if summary.get('status')=='COMPLETE':
                                require(sha256_file(jobdir/'best_state.pt')==summary['best_state_sha256'],'Selected best file changed: '+name)
                                require(bool(summary.get('technical_only',False))==technical,'Smoke/final namespace contamination')
                                imported=(jobdir/'REUSE_AUDIT.json').is_file()
                                require(technical or row['method']!='global' or imported,
                                        'Production K5 Global must have verified K3 dependency provenance')
                                entry.update(summary=summary,status='IMPORTED_VERIFIED' if imported else 'COMPLETE')
                            elif summary.get('status')=='STRUCTURAL_GLOBAL_FALLBACK':
                                require(spec['method'] in ('full_ft','l2sp'),'Unsupported fallback method')
                                require(summary.get('actual_local_train_customers')==0 and summary.get('neural_fit_completed') is False,'Fallback counted as neural fit')
                                entry.update(summary=summary,status='STRUCTURAL_GLOBAL_FALLBACK',
                                    virtual_global_job_id=job_id(row['model'],row['seed'],'global',None))
                            break
                    if entry['status']=='MISSING' and (jobdir/'FAILURE.json').is_file():entry['status']='FAILED'
            except Exception as exc:
                # Retain corrupt completions; never turn them into silent refits.
                entry.update(status='FAILED_INTEGRITY',integrity_error=str(exc))
            for role in ('selection','test'):
                p=jobdir/'predictions'/role
                if (p/'PREDICTION_BANK.json').is_file():entry['predictions'][role]=str(p)
        return result

    def record_register(self,entries,*,technical=False):
        folder=self.technical if technical else self.run_dir
        rows=[]
        for entry in entries.values():
            summary=entry['summary'] or {};spec=entry['spec'] or {}
            rows.append({k:entry.get(k) for k in ('ordinal','job_id','model','seed','method','cluster')}|{
                'status':entry['status'],'fingerprint':spec.get('fingerprint'),
                'neural_fit_completed':entry['status'] in ('COMPLETE','REUSED_VERIFIED') and (technical or entry['method']!='global'),
                'historical_Global_dependency':not technical and entry['method']=='global' and entry['status']=='IMPORTED_VERIFIED',
                'technical_only':technical,'actual_local_train_n':summary.get('actual_local_train_customers'),
                'best_step':summary.get('best_step'),'end_step':summary.get('end_step'),
                'max_steps':spec.get('max_steps',entry.get('max_steps')),
                'stop_reason':summary.get('stop_reason'),'best_state_sha256':summary.get('best_state_sha256'),
                'selection_bank_recorded':'selection' in entry['predictions'],
                'test_bank_recorded':'test' in entry['predictions'],
                'global_fallback':entry['status']=='STRUCTURAL_GLOBAL_FALLBACK'})
        write_csv(folder/'JOB_REGISTER.csv',rows)
        dump_json(folder/'JOB_REGISTER.json',{'expected_paths':32 if technical else 384,'rows':rows,
            'updated_at':utc_now(),'technical_only':technical,
            'verified_fit_count':sum(r['neural_fit_completed'] for r in rows),
            'historical_Global_dependencies_imported':sum(r['historical_Global_dependency'] for r in rows),
            'completed_logical_state_count':sum(r['status'] in GOOD_FITS for r in rows),
            'structural_fallback_count':sum(r['global_fallback'] for r in rows),
            'incomplete_count':sum(r['status'] not in GOOD_FITS for r in rows)})

    def expected_spec(self,entry,entries,*,technical=False):
        """Resolve the scientific job without changing a stored completion/spec."""
        if entry['method']=='global' and not technical:
            from .global_reuse import expected_global_spec
            return expected_global_spec(self,entry)
        ids=self.prepared.ids if entry['method']=='global' else self.prepared.ids_by_cluster[entry['cluster']]
        anchor=None;anchorsha=None
        if entry['method'] in ('full_ft','l2sp'):
            parent=entries[job_id(entry['model'],entry['seed'],'global',None)]
            require(parent['status'] in ('COMPLETE','REUSED_VERIFIED','IMPORTED_VERIFIED'),
                    'Global same-model/seed anchor is not complete')
            anchor=Path(parent['job_dir'])/'best_state.pt';anchorsha=parent['summary']['best_state_sha256']
            require(sha256_file(anchor)==anchorsha,'Same-model/seed Global anchor changed')
        spec=make_job_spec(self.settings,entry['model'],entry['seed'],entry['method'],entry['cluster'],ids,
            self.input_identity(ids,technical),self.source,self.runtime,anchor,anchorsha,technical)
        return spec

    def ensure_spec(self,entry,entries,*,technical=False):
        spec=self.expected_spec(entry,entries,technical=technical)
        directory=Path(entry['job_dir']);directory.mkdir(parents=True,exist_ok=True)
        target=directory/'FORECAST_JOB.json'
        if target.is_file():
            existing=load_json(target)
            require(existing['fingerprint']==spec['fingerprint'],'Job identity changed; use a new revision')
            # Absolute paths are operational; hashes/order remain identical across PCs.
            if existing.get('anchor_state_path')!=spec.get('anchor_state_path'):
                immutable_record(directory/'path_relocations','PREVIOUS_SPEC',existing)
                dump_json(target,spec)
        else:dump_json(target,spec)
        entry['spec']=spec
        return spec

    def prediction(self,entry,entries,role,*,technical=False,test_reader=None):
        require(entry['status'] in GOOD_FITS,'Prediction requires a verified fit or declared structural fallback')
        if entry['status']=='STRUCTURAL_GLOBAL_FALLBACK':
            parent=entries[entry['virtual_global_job_id']]
            require(role in parent['predictions'],'Global prediction required for structural fallback')
            return {'status':'STRUCTURAL_GLOBAL_FALLBACK','source_job_id':parent['job_id'],'role':role}
        spec=entry['spec'];ids=spec['ids']
        bank=self.bank(ids,role,7 if technical else None,test_reader=test_reader)
        directory=Path(entry['job_dir'])/'predictions'/role
        record=bank_status(directory,spec,bank)
        if record:
            require(record['best_state_sha256']==entry['summary']['best_state_sha256'],'Prediction weights changed')
        else:
            record=worker_call(self.root,Path(entry['job_dir'])/'worker_evidence','predict_'+role,
                spec=spec,training_summary=entry['summary'],job_directory=entry['job_dir'],bank_directory=str(directory))
            require(record.get('status')=='COMPLETE','Prediction bank was not completed')
            bank_status(directory,spec,bank)
        entry['predictions'][role]=str(directory)
        return record

    def train_paths(self,*,technical=False,models=MODELS,seeds=SEEDS,job_limit=0):
        self.resolved(refresh=True)
        entries=self.entries(technical=technical);used=0;failures=[];limited=False
        folder=self.technical if technical else self.run_dir
        register_path=folder/'REUSE_REGISTER.json'
        reuse=self.reuse or (load_json(register_path) if register_path.is_file() else inventory(None))
        for name,entry in entries.items():
            if entry['model'] not in models or entry['seed'] not in seeds:continue
            try:
                require(not entry.get('integrity_error'),
                        'Stored state requires integrity review: '+str(entry.get('integrity_error')))
                if entry['method']=='global' and not technical:
                    # Production Globals are imported from accepted K3 only.
                    # A failed dependency can never fall through to a new fit.
                    from .global_reuse import import_global_dependency
                    summary=import_global_dependency(self,entry)
                    entry.update(summary=summary,status='IMPORTED_VERIFIED')
                    self.ensure_spec(entry,entries,technical=False)
                    self.prediction(entry,entries,'selection',technical=False)
                    log('GLOBAL IMPORTED_VERIFIED '+name)
                    continue
                # A bounded run leaves later paths unattempted. Do not resolve
                # missing Global anchors and mislabel those paths as failed fits.
                if entry['status'] not in GOOD_FITS and job_limit and used>=job_limit:
                    limited=True;continue
                if entry['method'] in ('full_ft','l2sp'):
                    parent=entries[job_id(entry['model'],entry['seed'],'global',None)]
                    if parent['status'] not in ('COMPLETE','REUSED_VERIFIED','IMPORTED_VERIFIED'):
                        entry.update(status='BLOCKED_GLOBAL_DEPENDENCY',
                                     blocked_by=parent['job_id'])
                        continue
                self.ensure_spec(entry,entries,technical=technical)
                if entry['status'] not in GOOD_FITS:
                    used+=1
                    log(('SMOKE ' if technical else 'FIT ')+name)
                    summary=worker_call(self.root,Path(entry['job_dir'])/'worker_evidence','train',
                        spec=entry['spec'],job_directory=entry['job_dir'])
                    require(summary.get('fingerprint')==entry['spec']['fingerprint'],'Worker fit identity differs')
                    require(summary.get('status') in ('COMPLETE','STRUCTURAL_GLOBAL_FALLBACK'),'Unsuccessful fit status')
                    entry.update(summary=summary,status=summary['status'])
                    if entry['status']=='STRUCTURAL_GLOBAL_FALLBACK':
                        entry['virtual_global_job_id']=job_id(entry['model'],entry['seed'],'global',None)
                else:log('FIT reused verified completion '+name)
                self.prediction(entry,entries,'selection',technical=technical)
                # Persist even if summary pointer is briefly locked by a scanner.
                immutable_record(Path(entry['job_dir'])/'events','PATH_COMPLETE',{
                    'status':entry['status'],'fingerprint':entry['spec']['fingerprint'],
                    'selection_role_complete':True,'at':utc_now()})
            except KeyboardInterrupt:raise
            except Exception as exc:
                failure={'status':'FAILED','job_id':name,'error_type':type(exc).__name__,
                    'error':str(exc),'traceback':traceback.format_exc(),'at':utc_now(),
                    'prior_fit_status':entry['status'],'completed_fit_preserved':entry['status'] in GOOD_FITS}
                dump_json(Path(entry['job_dir'])/'FAILURE.json',failure)
                failures.append(failure)
                if entry['status'] not in GOOD_FITS:entry['status']='FAILED'
                log('PATH FAILED '+name+': '+str(exc))
            finally:self.record_register(entries,technical=technical)
        dump_json(register_path,reuse)
        dump_json(folder/'DATA_ACCESS_AUDIT_TRAIN_DEV.json',self.prepared.audit())
        expected=32 if technical else 384
        complete=sum(e['status'] in GOOD_FITS and
            ('selection' in e['predictions'] or (e['status']=='STRUCTURAL_GLOBAL_FALLBACK' and
                'selection' in entries[e['virtual_global_job_id']]['predictions'])) for e in entries.values())
        report={'status':'COMPLETE' if complete==expected and not failures else 'PARTIAL',
            'technical_only':technical,'expected_paths':expected,'completed_paths':complete,
            'neural_fit_completed':sum(e['status'] in ('COMPLETE','REUSED_VERIFIED') and
                (technical or e['method']!='global') for e in entries.values()),
            'completed_logical_states':sum(e['status'] in GOOD_FITS for e in entries.values()),
            'structural_global_fallback':sum(e['status']=='STRUCTURAL_GLOBAL_FALLBACK' for e in entries.values()),
            'failed_attempts_this_call':failures,'job_limit_reached':limited,
            'models_requested':list(models),'seeds_requested':list(seeds),'new_or_resumed_jobs_this_call':used,
            'production_Global_retraining_permitted':False,
            'Global_dependencies_imported':sum(e['method']=='global' and e['status']=='IMPORTED_VERIFIED' for e in entries.values()),
            'completed_new_local_fits':sum(e['method']!='global' and e['status'] in GOOD_FITS-{'STRUCTURAL_GLOBAL_FALLBACK'} for e in entries.values()),
            'test_values_opened':False,'completed_at':utc_now()}
        dump_json(folder/('SMOKE_TRAIN_DEV.json' if technical else 'TRAIN_DEV_STATUS.json'),report)
        from .reporting import budget_report
        budget_report(folder,entries,self.settings,technical=technical)
        return entries,report

    def smoke(self):
        self.shape()
        if (self.technical/'SMOKE_ACCEPTED.json').is_file():
            self.verify_technical_acceptance()
            status_path=self.technical/'SMOKE_STATUS.json'
            if status_path.is_file():
                report=load_json(status_path)
                require(report.get('status')=='COMPLETE' and report.get('technical_only') is True,
                        'Accepted Smoke status conflicts with verified technical evidence')
            else:
                # Acceptance is committed only after fitting, DEV calibration
                # and technical metrics succeeded. Recover a missing convenience
                # status after a process stop without refitting/recalibrating.
                report={'status':'COMPLETE','technical_only':True,'expected_paths':32,
                    'completed_paths':32,'calibration_status':'COMPLETE',
                    'development_metrics_status':'COMPLETE',
                    'recovered_status_from_verified_acceptance':True}
                dump_json(status_path,report)
            log('SMOKE reused verified32 paths, exact DEV banks and accepted technical calibration.')
            return {**report,'reused_verified':True}
        entries,report=self.train_paths(technical=True,models=MODELS,seeds=(42,))
        from .evaluation import calibrate_run, evaluate_development_smoke
        calibration=calibrate_run(self.prepared,self.technical,entries,models=MODELS,
            technical_only=True,expected_seeds=(42,),cluster_subset=(0,))
        metrics=evaluate_development_smoke(self.prepared,self.technical,entries,calibration)
        report['calibration_status']=calibration.get('status')
        report['development_metrics_status']=metrics.get('status')
        if report['status']=='COMPLETE' and calibration.get('status')=='COMPLETE' and metrics.get('status')=='COMPLETE':
            accepted={'draft_fingerprint':self.draft_fingerprint,'paths':32,
                'job_fingerprints':{k:v['spec']['fingerprint'] for k,v in entries.items()},
                'calibration_sha256':sha256_file(self.technical/'calibration/CALIBRATION.json'),
                'technical_only':True,'not_final_3seed_reliability':True}
            save_once(self.technical/'SMOKE_ACCEPTED.json',accepted)
        else:report['status']='PARTIAL'
        dump_json(self.technical/'SMOKE_STATUS.json',report)
        return report

    def verify_technical_acceptance(self):
        """Read and verify acceptance evidence; no fit/calibration or file rewrite."""
        require((self.technical/'SHAPE_ACCEPTED.json').is_file(),'Shape must pass all fixed model dimensions before Freeze')
        require((self.technical/'SMOKE_ACCEPTED.json').is_file(),'All32 Smoke paths and technical DEV checks must pass before Freeze')
        shape=load_json(self.technical/'SHAPE_ACCEPTED.json')
        shape_path=self.technical/'shape/SHAPE_TRANSFER_REPORT.json'
        require(shape.get('draft_fingerprint')==self.draft_fingerprint and shape_path.is_file()
                and shape.get('report_sha256')==sha256_file(shape_path),
                'Current Shape evidence is missing or changed; rerun the verified Shape stage')
        shape_report=load_json(shape_path)
        require(shape_report.get('status')=='PASS' and len(shape_report.get('records',[]))==48,
                'Current Shape evidence does not cover all48 fixed K5 dimensions')
        entries=self.entries(technical=True)
        accepted=load_json(self.technical/'SMOKE_ACCEPTED.json')
        require(accepted['draft_fingerprint']==self.draft_fingerprint,'Smoke was performed with another source/settings identity')
        require(len(entries)==32 and all(e.get('spec') is not None for e in entries.values()),
                'Smoke must contain all32 concrete job specifications')
        require(accepted['job_fingerprints']=={k:v['spec']['fingerprint'] for k,v in entries.items()},'Smoke job identity changed')
        require(all(e['status'] in GOOD_FITS for e in entries.values()),'Smoke fit evidence missing')
        calibration_path=self.technical/'calibration/CALIBRATION.json'
        require(calibration_path.is_file() and accepted.get('calibration_sha256')==sha256_file(calibration_path),
                'Accepted technical DEV calibration evidence is missing or changed')
        for e in entries.values():
            spec=self.expected_spec(e,entries,technical=True)
            require(e['spec']['fingerprint']==spec['fingerprint'],
                    'Accepted Smoke specification no longer matches current data/source/settings')
            source_entry=entries[e['virtual_global_job_id']] if e['status']=='STRUCTURAL_GLOBAL_FALLBACK' else e
            source_spec=source_entry['spec']
            bank=self.bank(source_spec['ids'],'selection',7)
            record=bank_status(Path(source_entry['job_dir'])/'predictions/selection',source_spec,bank)
            require(record is not None and record.get('best_state_sha256')==source_entry['summary']['best_state_sha256'],
                    'Technical DEV bank no longer matches its completed best state; rerun Smoke')
        return entries

    def freeze(self):
        self.resolved(refresh=True)
        entries=self.verify_technical_acceptance()
        # Full MONITOR/DEV identities and actual support are frozen BEFORE TEST opens.
        roles={}
        for cluster,ids in [('all',self.prepared.ids)]+[(str(c),v) for c,v in self.prepared.ids_by_cluster.items()]:
            roles[cluster]={role:self.bank(ids,role).summary for role in ('train','monitor','selection')}
        settings=validate_settings(self.settings,frozen=True)
        scientific={'settings':settings,'source':self.source,'preparation_identity':self.prepared.audit()['input_identities'],
            'fixed_membership':self.prepared.clusters,'ordered_ids':self.prepared.ids,
            'role_identities':{c:{r:s['value_mask_window_digest'] for r,s in d.items()} for c,d in roles.items()},
            'runtime_version_identity':runtime_version_identity(self.runtime),
            'k5_membership':self.prepared.k5_membership_identity,
            'global_dependency_source_reference':load_json(config_dir(self.root)/'K3_BASELINE_REFERENCE.json')}
        execution_fingerprint=canonical_digest(scientific)
        run=self.area/'runs'/(self.revision+'_'+execution_fingerprint[:24])
        relative=run.relative_to(self.root).as_posix()
        if self.contract:
            require(self.contract['execution_fingerprint']==execution_fingerprint,'Frozen scientific execution changed')
            log('FREEZE reused immutable contract '+relative);return self.contract
        run.mkdir(parents=True,exist_ok=True)
        contract={'schema':'JEET_EWELD_K5_FROZEN_EXECUTION_V1','status':'FROZEN_BEFORE_TEST',
            'revision':self.revision,'execution_fingerprint':execution_fingerprint,
            'draft_fingerprint':self.draft_fingerprint,'frozen_at':utc_now(),
            'technical_evidence_relative_path':self.technical.relative_to(self.root).as_posix(),
            'run_relative_path':relative,**scientific,'role_support':roles,
            'runtime_observation':self.runtime,'smoke_accepted_sha256':sha256_file(self.technical/'SMOKE_ACCEPTED.json'),
            'shape_accepted_sha256':sha256_file(self.technical/'SHAPE_ACCEPTED.json'),
            'cohort_uses_2020_presence_not_entirely_TRAIN_only':True,
            'test_was_previously_observed_in_B3':True,'fresh_confirmatory_holdout_claim':False,
            'test_was_previously_observed_in_accepted_K3':True,
            'scientific_scope':'post-hoc count/partition sensitivity; not isolated K causal effect',
            'historical_Global_24_reused_only_after_dependency_verification':True,
            'planned_new_local_fits':360,'logical_states':384,'planned_calibration_cells':80,
            'minimum20_warning_only':True,'standalone_B5_required':False,
            'actual_host':{'platform':sys.platform,'python_executable':sys.executable},
            'created_before_this_run_test_values_opened':True}
        save_once(run/'EXECUTION_CONTRACT.json',contract)
        self.run_dir=run;self.contract=contract;self.settings=settings
        save_once(run/'MASTER_DECISION.json',load_json(config_dir(self.root)/'authority/EWELD_K5_MASTER_DECISION.json'))
        save_once(run/'SOURCE_MANIFEST.json',self.source)
        dump_json(run/'INPUT_AUDIT_BEFORE_TEST.json',self.prepared.audit())
        if (self.technical/'REUSE_REGISTER.json').is_file():dump_json(run/'REUSE_REGISTER.json',load_json(self.technical/'REUSE_REGISTER.json'))
        ptr={'run_relative_path':relative,'revision':self.revision,'execution_fingerprint':execution_fingerprint,
             'technical_evidence_relative_path':contract['technical_evidence_relative_path'],
             'contract_sha256':sha256_file(run/'EXECUTION_CONTRACT.json')}
        save_once(self.revision_pointer,ptr);dump_json(self.pointer,ptr)
        self.record_register(self.entries())
        log('FROZEN '+relative+' | no TEST values opened')
        return contract

    def require_frozen(self):
        require(self.contract is not None and self.run_dir is not None,'Run Shape, Smoke and Freeze before this stage')
        require(sha256_file(self.run_dir/'EXECUTION_CONTRACT.json')==load_json(self.revision_pointer)['contract_sha256'], 'Frozen contract checksum changed')

    def train_dev(self,models=MODELS,seeds=SEEDS,job_limit=0):
        self.require_frozen()
        entries,report=self.train_paths(models=models,seeds=seeds,job_limit=job_limit)
        return report

    def calibrate(self):
        self.require_frozen()
        entries=self.entries()
        dependency_failures=[]
        # Rebuild/compare every existing spec against current frozen semantic data.
        for entry in entries.values():
            if entry['status'] in GOOD_FITS:
                try:self.ensure_spec(entry,entries)
                except KeyboardInterrupt:raise
                except Exception as exc:
                    dependency_failures.append({'job_id':entry['job_id'],'error_type':type(exc).__name__,
                        'error':str(exc),'completed_artifact_preserved':True})
                    entry['status']='FAILED_INTEGRITY'
                    entry['integrity_error']=str(exc)
        dump_json(self.run_dir/'CALIBRATION_DEPENDENCY_CHECK.json',{
            'status':'PASS' if not dependency_failures else 'PARTIAL',
            'failures':dependency_failures,'at':utc_now()})
        from .evaluation import calibrate_run
        result=calibrate_run(self.prepared,self.run_dir,entries,models=MODELS,expected_seeds=SEEDS)
        dump_json(self.run_dir/'DATA_ACCESS_AUDIT_CALIBRATION.json',self.prepared.audit())
        return result

    def evaluate(self,calibration=None):
        self.require_frozen();self.resolved(refresh=True)
        # Recompute deterministic coefficients from the same bound DEV banks.
        # This is verification, not a new selection using TEST results.
        calibration=self.calibrate() if calibration is None else calibration
        entries=self.entries()
        eligible,gate_failures=test_release_eligibility(entries,calibration)
        gate={'eligible_models':eligible,'incomplete_models':[m for m in MODELS if m not in eligible],
              'policy':'All48 model fits/dependencies/fallbacks and ten three-seed DEV calibration cells before new TEST predictions',
              'incomplete_reasons':gate_failures,
              'calibration_sha256':sha256_file(self.run_dir/'calibration/CALIBRATION.json'),'at':utc_now()}
        dump_json(self.run_dir/'TEST_RELEASE_GATE.json',gate)
        if not eligible:
            log('No model has complete three-seed DEV evidence; TEST values remain sealed.')
            return {'status':'PARTIAL','eligible_models':[],'test_values_opened':False}
        test=PreparedInputs(self.root,allow_test=True)
        fullbank=self.bank(test.ids,'test',test_reader=test)
        from .comparison_k3 import verify_k3_test_support
        verify_k3_test_support(self.root,self.run_dir,test)
        dump_json(self.run_dir/'TEST_SUPPORT.json',{'actual':fullbank.summary,
            'reference_customers':153,'reference_origins':51360,
            'reference_is_not_identity':True,'actual_customer_ids':[u for u in test.ids if len(fullbank.groups[u])],
            'zero_window_customer_ids':[u for u in test.ids if not len(fullbank.groups[u])],
            'no_future_zero_or_unfavorable_seed_exclusion':True})
        failures=[]
        for entry in entries.values():
            if entry['model'] not in eligible:continue
            try:
                self.ensure_spec(entry,entries)
                self.prediction(entry,entries,'test',test_reader=test)
            except KeyboardInterrupt:raise
            except Exception as exc:
                failure={'job_id':entry['job_id'],'error_type':type(exc).__name__,'error':str(exc),
                         'traceback':traceback.format_exc(),'at':utc_now()}
                failures.append(failure)
                dump_json(Path(entry['job_dir'])/'TEST_PREDICTION_FAILURE.json',failure)
                entry['predictions'].pop('test',None)
                log('TEST PREDICTION FAILED '+entry['job_id']+': '+str(exc))
            finally:self.record_register(entries)
        from .evaluation import evaluate_run
        result=evaluate_run(test,self.run_dir,entries,calibration,models=MODELS,expected_seeds=SEEDS)
        from .comparison_k3 import post_evaluate_comparison
        comparison=post_evaluate_comparison(self.run_dir,self.root)
        result['paired_K3_comparison_status']=comparison.get('status')
        if comparison.get('status')!='COMPLETE':result['status']='PARTIAL'
        result['prediction_failures_this_call']=failures
        if failures:result['status']='PARTIAL'
        dump_json(self.run_dir/'EVALUATION_STATUS.json',result)
        dump_json(self.run_dir/'DATA_ACCESS_AUDIT_TEST.json',test.audit())
        from .audit import write_execution_audit
        audit=write_execution_audit(self.run_dir,self.contract,entries,calibration,result,
                                    source_fingerprint=self.source['fingerprint'])
        result['execution_audit_status']=audit['status']
        if audit['status']!='PASS':result['status']='PARTIAL'
        dump_json(self.run_dir/'EVALUATION_STATUS.json',result)
        return result

    def status(self):
        entries=self.entries(technical=not bool(self.contract))
        recorded={}
        for name in ('RUN_STATUS.json','EVALUATION_STATUS.json','TRAIN_DEV_STATUS.json'):
            path=self.execution_dir/name
            if path.is_file():recorded[name]=load_json(path).get('status')
        result={'status':recorded.get('RUN_STATUS.json') or ('FROZEN' if self.contract else 'TECHNICAL_PREPARATION'),
            'recorded_stage_status':recorded,
            'revision':self.revision,'execution_dir':str(self.execution_dir),
            'planned_paths':len(entries),
            'completed_current_run_neural_fits':sum(e['status'] in ('COMPLETE','REUSED_VERIFIED') and
                (not self.contract or e['method']!='global') for e in entries.values()),
            'Global_dependencies_imported':sum(bool(self.contract) and e['method']=='global' and
                e['status']=='IMPORTED_VERIFIED' for e in entries.values()),
            'completed_logical_states':sum(e['status'] in GOOD_FITS for e in entries.values()),
            'structural_fallbacks':sum(e['status']=='STRUCTURAL_GLOBAL_FALLBACK' for e in entries.values()),
            'missing_or_failed':sum(e['status'] not in GOOD_FITS for e in entries.values()),
            'test_predictions_recorded':sum('test' in e['predictions'] for e in entries.values()),
            'updated_at':utc_now()}
        # Status is read-only and allowed while training owns the workspace lock.
        log(json.dumps(result,ensure_ascii=False));return result

    def run_all(self,models=MODELS,seeds=SEEDS,job_limit=0):
        if not self.contract:
            validation_path=self.technical/'VALIDATION_STATUS.json'
            validation=load_json(validation_path) if validation_path.is_file() else None
            if not (validation and validation.get('selftest',{}).get('status')=='PASS' and
                    validation.get('shape_status')=='PASS' and
                    validation.get('smoke',{}).get('status')=='COMPLETE'):
                validation=self.validate()
            require(validation['smoke']['status']=='COMPLETE','Smoke has incomplete paths; see exported evidence')
            # Freeze rechecks current shape/smoke hashes and all accepted native
            # job/bank identities. Production Global imports are still reverified.
            self.measured_stage('freeze',self.freeze)
        report=self.measured_stage('train_dev',lambda:self.train_dev(models,seeds,job_limit))
        calibration=self.measured_stage('calibrate',self.calibrate)
        # Bounded first-seed/first-model work is a normal partial run. Full
        # evaluation is allowed only for models satisfying the three-seed gate.
        evaluation=self.measured_stage('evaluate',lambda:self.evaluate(calibration))
        result={'status':'COMPLETE' if report['status']=='COMPLETE' and
                calibration.get('status')=='COMPLETE' and evaluation.get('status')=='COMPLETE' else 'PARTIAL',
            'train_dev':report,'calibration_status':calibration.get('status'),
            'evaluation_status':evaluation.get('status'),'at':utc_now()}
        dump_json(self.execution_dir/'RUN_STATUS.json',result)
        return result
