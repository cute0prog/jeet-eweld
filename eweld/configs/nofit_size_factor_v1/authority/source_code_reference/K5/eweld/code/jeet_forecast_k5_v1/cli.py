"""PowerShell-facing stored Spectral K5 runner. Same-workspace writes are locked."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import traceback
import uuid
import time

from jeet_portable.common import assert_repository
from .common import (MODELS,SEEDS,ForecastError,dump_json,immutable_record,
    log,owned_environment,require,stamp,utc_now,workspace_lock)
from .coordinator import AREA,Coordinator,worker_call

ACTIONS=('inspect','validate','shape','smoke','freeze','train_dev','calibrate','evaluate',
         'run_all','resume','status','export','pack_transfer','verify_transfer','restore_transfer','selftest')


def selection(text,allowed,cast=str):
    if not text:return tuple(allowed)
    values=tuple(cast(x.strip()) for x in text.split(','))
    require(len(values)==len(set(values)) and all(v in allowed for v in values),
            'Requested subset is outside the fixed model/seed matrix or has duplicates')
    # Always preserve predeclared seed/model order, not an accidental shell order.
    return tuple(v for v in allowed if v in values)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--action',choices=ACTIONS,required=True)
    parser.add_argument('--revision',default='main_v1');parser.add_argument('--models',default='')
    parser.add_argument('--seeds',default='');parser.add_argument('--job-limit',type=int,default=0)
    parser.add_argument('--reuse-root');parser.add_argument('--destination');parser.add_argument('--bundle')
    args=parser.parse_args(argv);root=Path(args.root).resolve()
    coordinator=None;failure=None;result=None;final_exit=1;export=None
    readonly=args.action in ('status','verify_transfer')
    area=root/AREA
    try:
        owned_environment(root);assert_repository(root)
        models=selection(args.models,MODELS);seeds=selection(args.seeds,SEEDS,int)
        require(args.job_limit>=0,'JobLimit must be nonnegative')
        if args.action not in ('train_dev','run_all','resume'):
            require(not args.models and not args.seeds and not args.job_limit,
                    'Models/Seeds/JobLimit only restrict TrainDev or RunAll/Resume; all-model Shape/Smoke/Freeze remain fixed')
        if args.action=='verify_transfer':
            require(args.bundle,'VerifyTransfer requires -Bundle')
            from .transfer import verify_transfer
            result=verify_transfer(Path(args.bundle),destination=Path(args.destination) if args.destination else None)
            log(json.dumps(result,ensure_ascii=False));return 0
        if args.action=='restore_transfer':
            require(args.bundle,'RestoreTransfer requires -Bundle')
            require(not args.destination or Path(args.destination).resolve()==root,
                    'RestoreTransfer writes only this installed -Root; omit -Destination')
            from .transfer import restore_transfer
            result=restore_transfer(Path(args.bundle),root)
            log(json.dumps(result,ensure_ascii=False));return 0
        if args.action=='selftest':
            with workspace_lock(root,'EWELD_K5_SELFTEST'):
                evidence=area/'diagnostics'/('SELFTEST_'+stamp()+'_'+uuid.uuid4().hex[:8])
                result=worker_call(root,evidence,'selftest',output_directory=str(evidence))
                from .reporting import export_result
                export=export_result(root,area,execution_dir=evidence)
                log('SELFTEST '+json.dumps(result,ensure_ascii=False))
                log('RETURN '+json.dumps(export,ensure_ascii=False))
            return 0
        # Status is read-only, including constructor; it does not acquire or edit
        # an active run's lock/markers. Everything else owns the existing lock.
        lock=contextlib.nullcontext() if readonly else workspace_lock(root,'EWELD_K5_'+args.action)
        with lock:
            coordinator=Coordinator(root,args.revision,reuse_root=args.reuse_root,readonly=readonly)
            if readonly:
                coordinator.status();return 0
            # User-authorized cross-project concurrency. No external GPU process
            # observation and no common GPU lease; the workspace lock above stays.
            command_started=time.monotonic()
            try:
                action=args.action
                if action=='inspect':result=coordinator.inspect()
                elif action=='validate':result=coordinator.validate()
                elif action=='shape':result=coordinator.shape()
                elif action=='smoke':result=coordinator.smoke()
                elif action=='freeze':result=coordinator.freeze()
                elif action=='train_dev':result=coordinator.train_dev(models,seeds,args.job_limit)
                elif action=='calibrate':result=coordinator.calibrate()
                elif action=='evaluate':result=coordinator.evaluate()
                elif action in ('run_all','resume'):result=coordinator.run_all(models,seeds,args.job_limit)
                elif action=='status':result=coordinator.status()
                elif action=='export':result={'status':'EXPORT_REQUESTED'}
                elif action=='pack_transfer':
                    coordinator.require_frozen();require(args.destination,'PackTransfer requires -Destination')
                    from .transfer import pack_transfer
                    result=pack_transfer(root,coordinator.run_dir,Path(args.destination))
                else:raise ForecastError('Unsupported action')
                final_exit=2 if result.get('status') in ('PARTIAL','INCOMPLETE','FAILED') else 0
            except BaseException as exc:
                failure={'status':'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',
                    'stage':args.action,'error_type':type(exc).__name__,'error':str(exc),
                    'traceback':traceback.format_exc(),'at':utc_now(),
                    'completed_artifacts_preserved':True,
                    'resume_policy':'Committed full checkpoint where present; runtime explicitly records restart of unfinished job without committed checkpoint'}
                final_exit=130 if isinstance(exc,KeyboardInterrupt) else 1
                immutable_record(coordinator.execution_dir/'failures','FAILURE',failure)
                log(f"{failure['status']} {args.action}: {exc}")
            finally:
                immutable_record(coordinator.execution_dir/'events','COMMAND_PHASE_TIMING',{
                    'phase':args.action,'record_type':'command','elapsed_wall_seconds':time.monotonic()-command_started,
                    'includes_nested_worker_operations':True,'export_included':False,
                    'exclusive_GPU_measurement':False,'at':utc_now()})
                # Capture a partial result under the SAME workspace lock. Export
                # success cannot overwrite the native scientific stage's failure.
                from .reporting import export_result
                try:
                    export_started=time.monotonic()
                    export=export_result(root,area,execution_dir=coordinator.execution_dir,failure=failure)
                    log('RETURN ZIP '+str(export.get('zip_path',export.get('path',export.get('bundle_path','')))))
                    log('RETURN '+json.dumps(export,ensure_ascii=False))
                    immutable_record(coordinator.execution_dir/'events','COMMAND_PHASE_TIMING',{
                        'phase':'export','record_type':'export','elapsed_wall_seconds':time.monotonic()-export_started,
                        'includes_nested_worker_operations':False,'exclusive_GPU_measurement':False,
                        'at':utc_now()})
                except Exception as export_error:
                    log('Result export failed: '+str(export_error))
                    if final_exit==0:final_exit=1
                immutable_record(coordinator.execution_dir/'events','COMMAND_RESULT',{
                    'action':args.action,'result':result,'failure':failure,'export':export,
                    'final_exit_code':final_exit,'at':utc_now()})
    except BaseException as exc:
        failure={'status':'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',
            'stage':args.action,'error_type':type(exc).__name__,'error':str(exc),
            'traceback':traceback.format_exc(),'at':utc_now()}
        final_exit=130 if isinstance(exc,KeyboardInterrupt) else 1
        log(f"{failure['status']}: {exc}")
        if not readonly:
            try:
                evidence=area/'diagnostics'/(stamp()+'_'+uuid.uuid4().hex[:8])
                dump_json(evidence/'FAILURE.json',failure)
                # Constructor/preflight failure is explicitly diagnostic evidence,
                # not proof that the experiment's workspace or audit initialized.
                from .reporting import export_result
                export=export_result(root,area,execution_dir=evidence,failure=failure)
                log('DIAGNOSTIC RETURN '+json.dumps(export,ensure_ascii=False))
            except Exception as secondary:
                log('Diagnostic export unavailable: '+str(secondary))
    log('EWELD K5 '+args.action+' final_exit='+str(final_exit)+' | '+('PARTIAL' if final_exit==2 else 'see status above'))
    return final_exit


if __name__=='__main__':raise SystemExit(main())
