"""Isolated native operation; parent retains only the same-workspace write lock."""
from __future__ import annotations

import argparse
from pathlib import Path
import traceback

from .common import MODULE_DIR, dump_json, elapsed, load_json, owned_environment, require, utc_now
from .data import PreparedInputs


def execute(request):
    from . import runtime
    import time
    root=Path(request['root']).resolve()
    owned_environment(root)
    kind=request['kind'];source_root=MODULE_DIR/'vendor/jeet_original'
    if kind=='selftest':
        import unittest
        directory=root/'eweld/tests/forecast_spectral_k5_v1'
        suite=unittest.defaultTestLoader.discover(str(directory),pattern='test_*.py')
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        report={'status':'PASS' if result.wasSuccessful() else 'FAILED',
                'scope':'Synthetic contract fixtures only; no actual EWELD fit or GPU execution',
                'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
                'skipped':len(result.skipped),'native_model_execution':False,'real_EWELD_values_read':False}
        dump_json(Path(request['output_directory'])/'SELFTEST_REPORT.json',report)
        return report
    if kind=='runtime':
        # CPU probe reports CUDA availability without implicitly selecting a GPU job.
        return runtime.runtime_report('cpu')
    if kind=='verify_global_native':
        from .global_reuse import verify_native_global
        return verify_native_global(request['spec'], request['source_job_directory'],
                                    request['output_directory'], source_root)
    if kind=='shape':
        from .shape_k5 import shape_transfer_probe
        return shape_transfer_probe(source_root,request['settings'],request['ids_by_cluster'],
                                            request['output_directory'],request['settings']['device'])
    require(kind in ('train','predict_selection','predict_test'),'Unknown worker kind')
    spec=request['spec']
    inputs=PreparedInputs(root,allow_test=kind=='predict_test')
    expected_ids=inputs.ids if spec['method']=='global' else inputs.ids_by_cluster.get(spec.get('cluster'))
    require(spec.get('ids')==expected_ids,'Worker model channels differ from the fixed K5 consumer membership')
    if kind=='train':
        require(spec['method']!='global' or spec.get('technical_only') is True,
                'Production Global is an accepted dependency; automatic Global retraining is forbidden')
        train=inputs.bank(spec['ids'],'train')
        monitor=inputs.bank(spec['ids'],'monitor',first_days=7 if spec.get('technical_only') else None)
        identity=spec['data_semantic_identity']
        require(identity['train']==train.digest and identity['monitor']==monitor.digest and
                identity['train_keys']==train.keys_digest and identity['monitor_keys']==monitor.keys_digest,
                'Worker TRAIN/MONITOR identities differ from job specification')
        try:
            summary=runtime.train_job(spec,train,monitor,request['job_directory'],source_root,resume=True)
        except runtime.StructuralTransferFallback as exc:
            summary={'status':'STRUCTURAL_GLOBAL_FALLBACK','fingerprint':spec['fingerprint'],
                     'model':spec['model'],'method':spec['method'],'cluster':spec['cluster'],'seed':spec['seed'],
                     'ids':spec['ids'],'actual_local_train_n':0,'actual_local_train_customers':0,
                     'neural_fit_completed':False,'transfer':exc.report,
                     'fallback_source':'matching EWELD Global model/seed','technical_only':spec.get('technical_only',False)}
            dump_json(Path(request['job_directory'])/'STRUCTURAL_FALLBACK.json',summary)
        dump_json(Path(request['job_directory'])/'DATA_ACCESS_AUDIT.json',inputs.audit())
        return summary
    role='test' if kind=='predict_test' else 'selection'
    bank=inputs.bank(spec['ids'],role,first_days=7 if spec.get('technical_only') else None)
    from .predictions import predict_bank
    summary=dict(request['training_summary'])
    # Relocate only the already-hashed best file, not scientific identities.
    summary['best_state_path']=str(Path(request['job_directory'])/'best_state.pt')
    result=predict_bank(spec,summary,bank,request['bank_directory'],source_root)
    dump_json(Path(request['bank_directory'])/'DATA_ACCESS_AUDIT.json',inputs.audit())
    return result


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--request',required=True);p.add_argument('--response',required=True)
    args=p.parse_args(argv)
    output=Path(args.response)
    try:
        request=load_json(args.request)
        result=execute(request)
        ok=result.get('status') not in ('FAILED','INCOMPLETE')
        dump_json(output,{'worker_status':'COMPLETE' if ok else 'FAILED','result':result,'completed_at':utc_now()})
        return 0 if ok else 1
    except BaseException as exc:
        failure={'worker_status':'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',
                 'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),
                 'completed_at':utc_now()}
        try:dump_json(output,failure)
        except Exception:print(failure['traceback'],flush=True)
        print(failure['traceback'],flush=True)
        return 130 if isinstance(exc,KeyboardInterrupt) else 1


if __name__=='__main__':
    raise SystemExit(main())
