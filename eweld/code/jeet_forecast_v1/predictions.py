"""Exact-key, per-customer prediction banks; completion is separate from a fit."""
from __future__ import annotations

import io
from pathlib import Path
import time

import numpy as np

from .common import (dump_json, elapsed, file_identity, fingerprint, load_json, log,
    require, retry_io, safe_relative, sha256_file, utc_now, write_npz)
from .data import array_hash


def bank_status(directory, spec, bank, *, check_files=True):
    path=Path(directory)/'PREDICTION_BANK.json'
    if not path.is_file():return None
    record=load_json(path)
    require(record.get('status')=='COMPLETE','Existing prediction bank is not complete')
    require(record['job_fingerprint']==spec['fingerprint'],'Prediction belongs to another job')
    require(record['role']==bank.split and record['input_digest']==bank.digest,'Prediction input values/masks/keys changed')
    require(record['ordered_ids']==bank.ids,'Prediction model channel order differs')
    require(set(record['files'])=={u for u in bank.ids if len(bank.groups[u])},'Prediction customer support differs')
    if check_files:
        for uid,row in record['files'].items():
            p=safe_relative(Path(directory),row['relative_path'])
            require(file_identity(p)=={'sha256':row['sha256'],'bytes':row['bytes']},'Prediction bytes changed: '+uid)
    return record


def predict_bank(spec, training_summary, bank, directory, source_root):
    from .runtime import Predictor
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    done=bank_status(directory,spec,bank)
    if done:
        require(done['best_state_sha256']==training_summary['best_state_sha256'],'Prediction best-state identity differs')
        return {**done,'reused_verified':True}
    started=time.monotonic()
    predictor=Predictor(spec,training_summary,source_root,device=spec['device'])
    by_uid={u:[] for u in bank.ids}
    batch_records=[];last_log=started
    try:
        for batch in bank.iter_batches(predictor.batch_size,predictor.multivariate):
            predicted=np.asarray(predictor.predict_batch(batch),dtype=np.float64)
            require(predicted.shape==batch['target'].shape,'Native prediction shape/order differs from declared window')
            active=batch['metadata']['eligible']
            require(np.isfinite(predicted.transpose(0,2,1)[active]).all(),'Non-finite prediction on approved scoring support')
            origins=batch['metadata']['origins_ns']
            if predictor.multivariate:
                require(batch['metadata']['customer_ids']==bank.ids,'Multivariate prediction channel order changed')
                for b,t in enumerate(origins):
                    for c,uid in enumerate(bank.ids):
                        if active[b,c]:by_uid[uid].append((int(t),predicted[b,:,c].copy()))
            else:
                for b,uid in enumerate(batch['metadata']['customer_ids']):
                    by_uid[uid].append((int(origins[b]),predicted[b,:,0].copy()))
            batch_records.append(dict(predictor.last_report))
            if time.monotonic()-last_log>=20:
                log(f"PREDICT {bank.split} {spec['model']} seed={spec['seed']} {spec['method']} c={spec.get('cluster')} batches={len(batch_records)}")
                last_log=time.monotonic()
        verification=predictor.unchanged_report()
    finally:
        predictor.close()
    files={}
    for uid in bank.ids:
        expected=bank.customer(uid)
        predicted=sorted(by_uid[uid],key=lambda r:r[0])
        if len(expected['origins_ns'])==0:
            require(not predicted,'Model added an unapproved customer/origin')
            continue
        origins=np.array([t for t,_ in predicted],dtype=np.int64)
        require(np.array_equal(origins,expected['origins_ns']),'Model prediction dropped, duplicated or shifted approved origins: '+uid)
        values=np.stack([y for _,y in predicted])
        require(values.shape==expected['y'].shape and np.isfinite(values).all(),'Prediction target keys are incomplete')
        path=directory/(uid+'.npz')
        write_npz(path,origins_ns=origins,y=expected['y'],prediction=values,
                  customer_id=np.array(uid),role=np.array(bank.split),unit=np.array('kWh'),
                  job_fingerprint=np.array(spec['fingerprint']))
        files[uid]={'relative_path':path.name,**file_identity(path),'origins':len(origins),
                    'key_target_digest':array_hash(origins.astype('<i8'),expected['y'].astype('<f8')),
                    'key_digest':bank.prediction_key_digest(uid)}
    record={'schema':'JEET_EWELD8_PREDICTION_BANK_V1','status':'COMPLETE','role':bank.split,
        'job_fingerprint':spec['fingerprint'],'best_state_sha256':training_summary['best_state_sha256'],
        'ordered_ids':bank.ids,'input_digest':bank.digest,'key_digest':bank.keys_digest,'unit':'kWh',
        'files':files,'customers':len(files),'origins':bank.n_univariate,
        'forecast_clipping':False,'target_values_used_in_forward':False,
        'role_customer_support_preserved':True,'parameter_verification':verification,
        'batch_count':len(batch_records),'forward_wall_seconds':sum(float(x['wall_seconds']) for x in batch_records),
        'prediction_export_wall_seconds':elapsed(started),'completed_at':utc_now(),
        'technical_only':bool(spec.get('technical_only',False))}
    dump_json(directory/'PREDICTION_BANK.json',record)
    return record


def load_prediction(directory, uid, origins, y, *, expected_job_fingerprint=None):
    directory=Path(directory)
    manifest=load_json(directory/'PREDICTION_BANK.json')
    require(manifest.get('status')=='COMPLETE','Prediction bank incomplete')
    if expected_job_fingerprint:
        require(manifest['job_fingerprint']==expected_job_fingerprint,'Prediction job identity mismatch')
    require(uid in manifest['files'],'Missing customer prediction: '+uid)
    row=manifest['files'][uid];path=safe_relative(directory,row['relative_path'])
    payload=retry_io(path.read_bytes)
    import hashlib
    require(len(payload)==row['bytes'] and hashlib.sha256(payload).hexdigest()==row['sha256'],'Prediction file checksum mismatch')
    with np.load(io.BytesIO(payload),allow_pickle=False) as d:
        require(str(d['customer_id'].item())==uid and str(d['unit'].item())=='kWh','Prediction customer/unit mismatch')
        require(str(d['role'].item())==manifest['role'],'Prediction inner role differs from bank role')
        require(str(d['job_fingerprint'].item())==manifest['job_fingerprint'],'Prediction inner identity mismatch')
        require(np.array_equal(d['origins_ns'],origins) and np.array_equal(d['y'],y),'Prediction exact keys/targets differ')
        require(array_hash(d['origins_ns'].astype('<i8'),d['y'].astype('<f8'))==row['key_target_digest'],'Prediction target digest differs')
        p=np.asarray(d['prediction'],dtype=np.float64).copy()
        require(p.shape==y.shape and np.isfinite(p).all(),'Invalid prediction shape/values')
    return p

