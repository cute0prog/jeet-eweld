"""Approved EWELD cache reader. No raw ETL, reclustering, or silent support loss.

Native multivariate models use the union of approved origins with fixed channels.
An ineligible channel/origin has target_mask=0; all original scored keys remain.
TEST cache cannot be opened by a pretest reader. Neutral zero storage retains mask0.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from .common import (ForecastError, HOUR_NS, config_dir, fingerprint, load_json,
    read_csv, require, retry_io, safe_relative, sha256_file, uid_key)


ROLES={'train':('2018-01-01','2020-01-01'),
       'monitor':('2020-01-01','2020-07-01'),
       'selection':('2020-07-01','2021-01-01'),
       'test':('2021-01-01','2022-01-01')}


def timestamp_ns(text):
    return int(np.datetime64(str(text),'ns').astype(np.int64))


def array_hash(*arrays):
    h=hashlib.sha256()
    for value in arrays:
        a=np.ascontiguousarray(value)
        h.update(str(a.dtype).encode('ascii'))
        h.update(json.dumps(list(a.shape)).encode('ascii'))
        h.update(a.tobytes())
    return h.hexdigest()


class PreparedInputs:
    def __init__(self, root, authority=None, *, allow_test=False, strict=True):
        self.root=Path(root).resolve()
        self.allow_test=bool(allow_test)
        self.strict=strict
        self.authority=authority or load_json(config_dir(root)/'authority/EWELD_K3_8MODEL_EXPERIMENT_CONTRACT.json')
        self.expected=self.authority['input_identities']
        self.pointer=load_json(self.root/'.local/CURRENT_PREPARATION.json')
        self.path=safe_relative(self.root,self.pointer['preparation_relative_path'])
        require(self.pointer['status']=='PREPARATION_READY','Current preparation is not ready')
        for k in ('preparation_fingerprint','cohort_fingerprint','partition_fingerprint','portable_preparation_fingerprint'):
            if strict:require(self.pointer.get(k)==self.expected[k], 'Master preparation identity differs: '+k)
        self.manifest=load_json(self.path/'preparation_manifest.json')
        require(self.manifest['status']=='COMPLETE','Incomplete preparation manifest')
        self.access_log=[]
        self.verified={}
        self.summary=load_json(self.checked('preparation_summary.json'))
        self.protocol=self.summary['data_protocol']
        require(int(self.protocol['history_hours'])==504 and int(self.protocol['horizon_hours'])==24,'H504/h24 changed')
        require(int(self.protocol['origin_step_hours'])==24 and int(self.protocol['cutoff_hour'])==0,'Daily00 origins changed')
        require(self.protocol['primary_window_policy']=='masked_no_imputation','Primary mask policy changed')
        require(float(self.protocol['minimum_history_presence_fraction'])==.95,'EWELD history95 policy changed')
        require(self.protocol['hourly_aggregation']=='sum_exactly_four_unique_aligned_finite_quarters', 'EWELD kWh adapter changed')
        require(self.protocol['mask_meaning']=='published_released_value_exists_not_original_observation','Released mask changed')
        for role,bounds in ROLES.items():
            require(tuple(self.protocol['splits'][role])==bounds,'Split boundary changed: '+role)
        cohort=read_csv(self.checked('cohort.csv'))
        self.ids=sorted([r['unique_id'] for r in cohort],key=uid_key)
        require(len(self.ids)==len(set(self.ids)),'Duplicate cohort customer')
        membership_path=self.path/'partition/membership.csv'
        if strict:
            require(sha256_file(membership_path)==self.expected['baseline_membership_csv_sha256'], 'Fixed K3 membership hash changed')
            require(sha256_file(self.checked('W168.csv'))==self.expected['W168_csv_sha256'],'W168 hash changed')
        membership=read_csv(membership_path)
        require([r['unique_id'] for r in membership]==self.ids,'K3 membership order changed')
        self.clusters={r['unique_id']:int(r['cluster_label']) for r in membership}
        self.ids_by_cluster={i:[u for u in self.ids if self.clusters[u]==i] for i in range(3)}
        if strict:
            require(len(self.ids)==156 and [len(v) for v in self.ids_by_cluster.values()]==[66,48,42], 'Fixed K3 cohort differs')
        require(set(self.clusters.values())=={0,1,2},'Expected existing K3 labels0/1/2')
        self._series={}
        self._rows={}

    def checked(self, relative):
        require(relative in self.manifest['artifacts_sha256'],'Unregistered preparation file: '+relative)
        require(self.allow_test or ('hourly_test2021/' not in relative and relative!='windows_test.csv'),
                'Pretest command cannot read 2021 cache/window values')
        path=safe_relative(self.path,relative)
        if relative not in self.verified:
            digest=sha256_file(path)
            require(digest==self.manifest['artifacts_sha256'][relative], 'Consumed preparation file hash differs: '+relative)
            self.verified[relative]={'sha256':digest,'bytes':path.stat().st_size}
            self.access_log.append({'relative_path':relative,'purpose':'verify_consumed_file'})
        return path

    def series(self, uid, role):
        require(uid in self.ids,'Unknown customer')
        require(role in ROLES,'Unknown role')
        require(role!='test' or self.allow_test,'2021 data are sealed in this command')
        key=(uid,role=='test')
        if key in self._series:return self._series[key]
        values=[];masks=[]
        parts=[('hourly_pretest','2018-01-01','2021-01-01')]
        if role=='test':parts.append(('hourly_test2021','2021-01-01','2022-01-01'))
        for directory,start,end in parts:
            relative=f'{directory}/{uid}.npz'
            path=self.checked(relative)
            content=retry_io(path.read_bytes)
            require(hashlib.sha256(content).hexdigest()==self.manifest['artifacts_sha256'][relative],
                    'Hourly file changed between verification and consumption')
            with np.load(io.BytesIO(content),allow_pickle=False) as d:
                require(str(d['unique_id'].item())==uid,'Hourly customer identity mismatch')
                require(str(d['grid_start'].item())==start and str(d['grid_end_exclusive'].item())==end,'Hourly grid boundary mismatch')
                require(str(d['preparation_fingerprint'].item())==self.pointer['preparation_fingerprint'],'Hourly preparation identity mismatch')
                y=np.asarray(d['y'],dtype=np.float64).copy()
                mask=np.asarray(d['released_mask']).copy()
                require(y.ndim==1 and mask.shape==y.shape,'Hourly arrays have unexpected shape')
                require(len(y)==(timestamp_ns(end)-timestamp_ns(start))//HOUR_NS,'Hourly length differs from declared grid')
                require(np.isin(mask,[0,1]).all(),'Released mask is not binary')
                require(np.isfinite(y).all(),'Non-finite stored hourly value')
                require(np.all(y[mask==0]==0),'Unavailable hourly storage is not neutral0/mask0')
                values.append(y);masks.append(mask.astype(np.uint8))
        result=(np.concatenate(values),np.concatenate(masks))
        self._series[key]=result
        return result

    def window_rows(self, role):
        require(role in ROLES,'Unknown role')
        require(role!='test' or self.allow_test,'2021 window keys are sealed in this command')
        if role not in self._rows:
            rows=read_csv(self.checked(f'windows_{role}.csv'))
            seen=set();converted=[]
            low,high=map(timestamp_ns,ROLES[role]);base=timestamp_ns('2018-01-01')
            for r in rows:
                uid=r['unique_id'];t=timestamp_ns(r['origin']);idx=int(r['origin_index'])
                require(uid in self.ids,'Window outside fixed cohort')
                require(r['split']==role and int(r.get('primary_eligible',1))==1,'Unapproved role window')
                require(low<=t and t+24*HOUR_NS<=high and t%(24*HOUR_NS)==0,'Window target crossed its fixed role')
                require(t==base+idx*HOUR_NS and idx>=504,'Window origin index or history boundary differs')
                require((uid,t) not in seen,'Duplicate approved customer/origin key')
                seen.add((uid,t));converted.append((uid,t,idx))
            converted.sort(key=lambda r:(uid_key(r[0]),r[1]))
            self._rows[role]=converted
        return self._rows[role]

    def bank(self, ids, role, *, first_days=None):
        require(list(ids)==sorted(set(ids),key=uid_key),'Model channel/customer order must be numeric UID order')
        require(set(ids).issubset(self.ids),'Unknown model channels')
        return RoleBank(self,list(ids),role,first_days=first_days)

    def audit(self):
        return {'preparation_relative_path':self.pointer['preparation_relative_path'],
                'input_identities':{k:self.pointer.get(k) for k in ('preparation_fingerprint','cohort_fingerprint','partition_fingerprint','portable_preparation_fingerprint')},
                'cohort_ids':self.ids,'cluster_sizes':{str(k):len(v) for k,v in self.ids_by_cluster.items()},
                'consumed_files_verified':self.verified,'access_log':self.access_log,
                'test_value_access_allowed':self.allow_test,
                'whole_raw_cache_audit_performed':False,
                'raw_preparation_or_reclustering_performed':False,
                'minimum20_policy':'warning_only_not_used_for_selection_or_execution'}


class RoleBank:
    def __init__(self, prepared, ids, split, first_days=None):
        self.prepared=prepared;self.ids=list(ids);self.split=split
        self.history_hours=504;self.horizon_hours=24
        self.first_days=first_days
        wanted=set(ids)
        rows=[r for r in prepared.window_rows(split) if r[0] in wanted]
        if first_days is not None:
            require(isinstance(first_days,int) and first_days>0,'first_days must be positive')
            end=timestamp_ns(ROLES[split][0])+first_days*24*HOUR_NS
            rows=[r for r in rows if r[1]<end]
        self.records=rows
        self.id_index={u:i for i,u in enumerate(ids)}
        self.groups={u:np.array([i for i,r in enumerate(rows) if r[0]==u],dtype=np.int64) for u in ids}
        self.origins_ns=np.array(sorted({r[1] for r in rows}),dtype=np.int64)
        self.origin_index={int(t):i for i,t in enumerate(self.origins_ns)}
        self.approved=np.zeros((len(self.origins_ns),len(ids)),dtype=bool)
        for u,t,idx in rows:self.approved[self.origin_index[t],self.id_index[u]]=True
        self.n_univariate=len(rows);self.n_multivariate=len(self.origins_ns)
        require(self.n_univariate>0,f'No approved {split} windows for requested members')
        self._series={u:prepared.series(u,split) for u in ids}
        missing=0;zero_targets=0;signed_targets=0
        digest=hashlib.sha256()
        digest.update(json.dumps({'ids':ids,'split':split,'history':504,'horizon':24,'first_days':first_days},sort_keys=True).encode())
        for u,t,idx in rows:
            y,m=self._series[u];require(idx+24<=len(y),'Approved window outside cache')
            hm=m[idx-504:idx];tm=m[idx:idx+24]
            require(hm.sum()>=math.ceil(.95*504) and bool(tm.all()),'Approved window no longer passes EWELD mask contract')
            x=y[idx-504:idx];target=y[idx:idx+24]
            require(np.all(x[hm==0]==0),'Unavailable window history must remain0/mask0')
            missing+=int((hm==0).sum());zero_targets+=int((target==0).sum());signed_targets+=int((target<0).sum())
            digest.update(u.encode()+b'\0'+np.array([t],dtype='<i8').tobytes())
            digest.update(x.astype('<f8').tobytes());digest.update(hm.astype('u1').tobytes())
            digest.update(target.astype('<f8').tobytes());digest.update(tm.astype('u1').tobytes())
        self.univariate_digest=digest.hexdigest()
        # Native multivariate forecasts also consume inactive channels' histories.
        # Bind those causal values/masks too, even when that channel has no target.
        panel_digest=hashlib.sha256()
        panel_digest.update(json.dumps({'ids':ids,'split':split,'history':504,'horizon':24,'first_days':first_days},sort_keys=True).encode())
        for row_idx,t in enumerate(self.origins_ns):
            idx=(int(t)-timestamp_ns('2018-01-01'))//HOUR_NS
            panel_digest.update(np.array([t],dtype='<i8').tobytes())
            for c,u in enumerate(ids):
                y,m=self._series[u]
                panel_digest.update(u.encode()+b'\0')
                panel_digest.update(y[idx-504:idx].astype('<f8').tobytes())
                panel_digest.update(m[idx-504:idx].astype('u1').tobytes())
                panel_digest.update(bytes([int(self.approved[row_idx,c])]))
                if self.approved[row_idx,c]:panel_digest.update(y[idx:idx+24].astype('<f8').tobytes())
        self.multivariate_digest=panel_digest.hexdigest()
        self.digest=fingerprint({'univariate':self.univariate_digest,'multivariate':self.multivariate_digest})
        self.keys_digest=fingerprint([(u,t,24) for u,t,_ in rows])
        self.summary={'split':split,'ids':ids,'windows':len(rows),'customers':len(ids),
            'actual_participating_customers':len([u for u in ids if len(self.groups[u])]),
            'customers_without_role_windows':[u for u in ids if not len(self.groups[u])],
            'window_counts_per_customer':{u:len(self.groups[u]) for u in ids},
            'union_origins':self.n_multivariate,'first_days':first_days,
            'missing_history_hours':missing,'zero_target_hours':zero_targets,'negative_target_hours':signed_targets,
            'history_imputed_hours':0,'value_mask_window_digest':self.digest,
            'univariate_value_mask_window_digest':self.univariate_digest,
            'multivariate_value_mask_window_digest':self.multivariate_digest,
            'keys_digest':self.keys_digest,'unit':'kWh','test_payload_opened':split=='test',
            'multivariate_support':'union of origins; fixed channels; unapproved target channels have mask0'}

    def get_batch(self, indices, multivariate=False):
        indices=np.asarray(indices,dtype=np.int64).reshape(-1)
        b=len(indices);n=len(self.ids) if multivariate else 1
        history=np.zeros((b,504,n),dtype=np.float32);mask=np.zeros_like(history)
        target=np.zeros((b,24,n),dtype=np.float32);target_mask=np.zeros_like(target)
        origins=[];customers=[]
        for j,row_idx in enumerate(indices):
            if multivariate:
                require(0<=row_idx<self.n_multivariate,'Multivariate batch index outside bank')
                t=int(self.origins_ns[row_idx]);idx=(t-timestamp_ns('2018-01-01'))//HOUR_NS
                for c,u in enumerate(self.ids):
                    y,m=self._series[u]
                    require(idx>=504 and idx+24<=len(y),'Panel origin outside actual time grid')
                    history[j,:,c]=y[idx-504:idx];mask[j,:,c]=m[idx-504:idx]
                    if self.approved[row_idx,c]:
                        target[j,:,c]=y[idx:idx+24];target_mask[j,:,c]=1
                origins.append(t)
            else:
                require(0<=row_idx<self.n_univariate,'Univariate batch index outside bank')
                u,t,idx=self.records[row_idx];y,m=self._series[u]
                history[j,:,0]=y[idx-504:idx];mask[j,:,0]=m[idx-504:idx]
                target[j,:,0]=y[idx:idx+24];target_mask[j,:,0]=1
                origins.append(t);customers.append(u)
        require(np.isfinite(history).all() and np.isfinite(target).all(),'float32 model conversion is non-finite')
        meta={'origins_ns':np.asarray(origins,dtype=np.int64),
              'customer_ids':self.ids.copy() if multivariate else customers,
              'eligible':target_mask[:,0,:].astype(bool),'multivariate':bool(multivariate)}
        return {'history':history,'mask':mask,'target':target,'target_mask':target_mask,
                'metadata':meta,'origins_ns':meta['origins_ns'],'customer_ids':meta['customer_ids']}

    def training_sample(self, seed, global_step, series_batch_size, windows_batch_size, multivariate=False):
        # Fixed per-step sampling removes a hidden sampler state at resume.
        size=int(windows_batch_size)
        require(size>0 and int(series_batch_size)>0,'Batch sizes must be positive')
        if multivariate:
            rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(global_step),20261205]))
            choice=rng.choice(self.n_multivariate,size=size,replace=self.n_multivariate<size)
        else:
            # Original audited B2 policy: shuffled customer epoch, no repeated
            # customer inside an epoch, retain the final smaller customer batch;
            # then sample windows uniformly from those customers' fixed bank.
            from .runtime import sample_window_indices
            active={u:self.groups[u] for u in self.ids if len(self.groups[u])}
            choice=sample_window_indices(active,seed=int(seed),global_step=int(global_step),
                series_batch_size=int(series_batch_size),windows_batch_size=size)
        return self.get_batch(choice,multivariate)

    def iter_batches(self, batch_size, multivariate=False):
        require(int(batch_size)>0,'Batch size must be positive')
        count=self.n_multivariate if multivariate else self.n_univariate
        for start in range(0,count,int(batch_size)):
            yield self.get_batch(np.arange(start,min(start+int(batch_size),count)),multivariate)

    def customer(self, uid):
        require(uid in self.groups,'Unknown bank customer')
        inds=self.groups[uid]
        if not len(inds):
            return {'origins_ns':np.empty(0,np.int64),'y':np.empty((0,24),np.float64),
                    'seasonal_24':np.empty((0,24)),'seasonal_168':np.empty((0,24))}
        origins=[];targets=[];s24=[];s168=[]
        y,m=self._series[uid]
        for i in inds:
            _,t,idx=self.records[int(i)];origins.append(t);targets.append(y[idx:idx+24])
            for lag,bank in ((24,s24),(168,s168)):
                # Missing source lag stays NA. It never removes a neural scoring key.
                bank.append(np.where(m[idx-lag:idx-lag+24],y[idx-lag:idx-lag+24],np.nan))
        return {'origins_ns':np.array(origins,np.int64),'y':np.stack(targets),
                'seasonal_24':np.stack(s24),'seasonal_168':np.stack(s168)}

    def prediction_key_digest(self, uid):
        return fingerprint({'uid':uid,'origins_ns':[self.records[int(i)][1] for i in self.groups[uid]],'horizon':24,'unit':'kWh'})

