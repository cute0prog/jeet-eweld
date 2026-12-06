from pathlib import Path
import json, hashlib, zipfile
import pandas as pd
import numpy as np

BASE=Path('/workspace/scratch/068741234efc/eweld_k5_master_review_20261206')
INP=BASE/'input/source_evidence'; OUT=BASE/'evidence';OUT.mkdir(exist_ok=True)
checks=[]
def test(name,a,b,atol=1e-9):
    aa=np.asarray(a);bb=np.asarray(b)
    try:
        av=aa.astype(float);bv=bb.astype(float)
        passed=aa.shape==bb.shape and bool(np.allclose(av,bv,rtol=1e-11,atol=atol,equal_nan=True))
        diff=float(np.nanmax(np.abs(av-bv))) if av.size and aa.shape==bb.shape else None
    except (ValueError,TypeError):
        passed=aa.shape==bb.shape and bool(np.array_equal(aa,bb));diff=None
    checks.append({'name':name,'passed':passed,'count':int(aa.size),'max_abs_difference':diff})

cs=pd.read_csv(INP/'evaluation/CUSTOMER_SEED.csv')
c=pd.read_csv(INP/'evaluation/CUSTOMER.csv')
s=pd.read_csv(INP/'evaluation/SUMMARY_64.csv')
ss=pd.read_csv(INP/'evaluation/SEED_SUMMARY.csv')
cl=pd.read_csv(INP/'evaluation/CLUSTER_SUMMARY.csv')
pairc=pd.read_csv(INP/'comparison_k3/CUSTOMER.csv')
pairs=pd.read_csv(INP/'comparison_k3/SUMMARY_64.csv')
bins=pd.read_csv(INP/'evaluation/TARGET_BIN_CONTRIBUTIONS.csv')
naive=pd.read_csv(INP/'evaluation/SEASONAL_SUMMARY.csv')
coef=pd.read_csv(INP/'calibration/COEFFICIENTS.csv')

test('row_counts',[len(cs),len(c),len(s),len(ss),len(cl),len(pairc),len(pairs),len(bins),len(coef)],[29376,9792,64,192,320,9792,64,960,80])
test('unique_customer_seed_keys',cs.duplicated(['model','method','customer','seed']).sum(),0)
test('unique_customer_keys',c.duplicated(['model','method','customer']).sum(),0)
test('three_seeds_per_customer',cs.groupby(['model','method','customer']).seed.nunique(),np.full(len(c),3))
test('each_model_method_customer_count',c.groupby(['model','method']).customer.nunique(),np.full(64,153))
test('no_structural_fallback',cs.structural_fallback.sum(),0)
test('customer_seed_mae_from_error_sum',cs.absolute_error_sum/cs.target_count,cs.mae)
test('customer_seed_rmse_from_error_sum',np.sqrt(cs.squared_error_sum/cs.target_count),cs.rmse)
test('customer_seed_smape_from_sum',cs.smape_sum/cs.target_count,cs.smape)
sg=cs[cs.method=='global'][['model','customer','seed','mae']].rename(columns={'mae':'g'})
j=cs.merge(sg,on=['model','customer','seed'],validate='many_to_one')
test('customer_seed_Global_MAE_reference',j.g,j.global_mae)
test('customer_seed_gain',(j.g-j.mae)/j.g*100,j.gain_pct)
avg=cs.groupby(['model','method','customer'],as_index=False)[['mae','rmse','smape']].mean()
j=c.merge(avg,on=['model','method','customer'],suffixes=('','_recalc'),validate='one_to_one')
for metric in ['mae','rmse','smape']:test('customer_seed_mean_'+metric,j[metric],j[metric+'_recalc'])
cg=c[c.method=='global'][['model','customer','mae']].rename(columns={'mae':'g'})
j=c.merge(cg,on=['model','customer'],validate='many_to_one')
test('customer_Global_MAE_reference',j.g,j.global_mae)
test('customer_gain_after_seed_metric_mean',(j.g-j.mae)/j.g*100,j.gain_pct)
test('customer_mae_difference',j.mae-j.g,j.absolute_mae_difference_method_minus_global)

def summarize(df,keys):
    out=[]
    for key,g in df.groupby(keys,sort=True):
        if not isinstance(key,tuple):key=(key,)
        r=dict(zip(keys,key));v=g.gain_pct
        r.update({f'mean_customer_{m}':g[m].mean() for m in ['mae','rmse','smape']})
        r.update({'complete_customers':len(g),'gain_defined_customers':v.notna().sum(),'improved_count':(v>0).sum(),'negative_transfer_count':(v<0).sum(),'severe_negative_transfer_count':(v<=-5).sum(),'negative_transfer_rate':(v<0).mean(),'severe_negative_transfer_rate':(v<=-5).mean(),'mean_gain_pct':v.mean(),'median_gain_pct':v.median(),'worst_gain_pct':v.min(),'absolute_harm_count_all_customers':(g.mae>g.global_mae).sum(),'absolute_tie_count_all_customers':(g.mae==g.global_mae).sum()})
        out.append(r)
    return pd.DataFrame(out)

for label,src,orig,keys in [('overall',c,s,['model','method']),('seed',cs,ss,['model','method','seed']),('cluster',c,cl,['model','method','cluster'])]:
    calc=summarize(src,keys);j=orig.merge(calc,on=keys,suffixes=('','_recalc'),validate='one_to_one')
    for metric in [a for a in calc.columns if a not in keys]:test(f'{label}_{metric}',j[metric],j[metric+'_recalc'])

j=pairc.merge(c,on=['model','method','customer'],suffixes=('','_k5src'),validate='one_to_one')
for metric in ['mae','rmse','smape']:
    test('paired_K5_matches_current_'+metric,j['k5_'+metric],j[metric])
    test('paired_customer_delta_'+metric,j['k5_'+metric]-j['k3_'+metric],j['difference_k5_minus_k3_'+metric])
test('paired_key_target_identity',j.key_target_digest,j.key_target_digest_k5src)
test('paired_target_count',j.target_count_per_seed,j.target_count_per_seed_k5src)
test('paired_no_customer_removal',pairc.customer_removal_performed.sum(),0)
test('paired_customer_relative_gain',(pairc.k3_mae-pairc.k5_mae)/pairc.k3_mae*100,pairc.relative_gain_k5_vs_k3_mae_pct)
pa=pairc.groupby(['model','method']).agg(**{f'mean_customer_{p}_{m}':(f'{p}_{m}','mean') for p in ['k3','k5'] for m in ['mae','rmse','smape']},**{f'mean_customer_difference_k5_minus_k3_{m}':(f'difference_k5_minus_k3_{m}','mean') for m in ['mae','rmse','smape']}).reset_index()
j=pairs.merge(pa,on=['model','method'],suffixes=('','_recalc'),validate='one_to_one')
for metric in [x for x in pa.columns if x not in ['model','method']]:test('paired_summary_'+metric,j[metric],j[metric+'_recalc'])
for p in ['k3','k5']:
    xx=pairc[['model','method','customer',p+'_mae']].rename(columns={p+'_mae':'mae'})
    gg=xx[xx.method=='global'][['model','customer','mae']].rename(columns={'mae':'global_mae'})
    xx=xx.merge(gg,on=['model','customer']);xx['gain_pct']=(xx.global_mae-xx.mae)/xx.global_mae*100;xx['rmse']=0.;xx['smape']=0.
    pp=summarize(xx,['model','method']);j=pairs.merge(pp,on=['model','method'],suffixes=('','_recalc'))
    for col in ['mean_gain_pct','median_gain_pct','worst_gain_pct','negative_transfer_count','severe_negative_transfer_count','negative_transfer_rate','severe_negative_transfer_rate','improved_count','absolute_tie_count_all_customers']:
        test('paired_'+p+'_vs_Global_'+col,j[p+'_within_partition_vs_Global_'+col],j[col])

agg=bins.groupby(['model','method'])[['mae_contribution','smape_contribution','target_fraction']].sum().reset_index()
j=s.merge(agg,on=['model','method'],validate='one_to_one')
test('neural_bin_mae_reconciles',j.mean_customer_mae,j.mae_contribution)
test('neural_bin_smape_reconciles',j.mean_customer_smape,j.smape_contribution)
test('neural_bin_target_fractions_sum_one',j.target_fraction,np.ones(len(j)))
j=naive.merge(agg,on=['model','method'],validate='one_to_one')
test('seasonal_bin_mae_reconciles',j.mean_eligible_customer_mae,j.mae_contribution)
test('seasonal_bin_smape_reconciles',j.mean_eligible_customer_smape,j.smape_contribution)
test('seasonal_bin_target_fractions_sum_one',j.target_fraction,np.ones(len(j)))
zero=bins[bins.target_bin=='ZERO'].groupby(['model','method']).smape_contribution.sum().reset_index()
zz=s.merge(zero,on=['model','method']);nv=naive[naive.method=='seasonal_naive_24h'][['model','mean_eligible_customer_smape']];zz=zz.merge(nv,on='model');nz=zero[zero.method=='seasonal_naive_24h'][['model','smape_contribution']].rename(columns={'smape_contribution':'naive_zero'});zz=zz.merge(nz,on='model')
zz['total_smape_gap']=zz.mean_customer_smape-zz.mean_eligible_customer_smape
zz['zero_gap']=zz.smape_contribution-zz.naive_zero
zz['zero_gap_fraction']=zz.zero_gap/zz.total_smape_gap
zz[['model','method','mean_customer_smape','total_smape_gap','smape_contribution','zero_gap','zero_gap_fraction']].to_csv(OUT/'K5_MASTER_ZERO_GAP64.csv',index=False)

test('calibration_completed_cells',len(coef[coef.status=='COMPLETE']),80)
test('calibration_three_seed',coef.completed_seed_count,np.full(80,3))
test('size_factor',coef.actual_local_train_n/(coef.actual_local_train_n+coef.n0),coef.nominal_size_factor)
test('unrounded_lambda_product',coef.lambda_fixed*coef.f_seed*coef.effective_size_factor*coef.stability_factor,coef.lambda_unrounded)
test('rounded_lambda',coef.lambda_unrounded.map(lambda v:round(v/.05)*.05),coef.lambda_hierarchical)

wide=s.pivot(index='model',columns='method',values='mean_customer_mae');risk=s.pivot(index='model',columns='method',values='negative_transfer_count')
trade=[]
for model in wide.index:
    for transfer in ['full_ft','l2sp']:
        r={'model':model,'transfer':transfer,'Global_MAE':wide.loc[model,'global']}
        for st in ['raw','fixed','hierarchical']:
            r[st+'_MAE']=wide.loc[model,f'{transfer}_{st}'];r[st+'_harm_count']=int(risk.loc[model,f'{transfer}_{st}'])
        r['hier_better_Global']=r['hierarchical_MAE']<r['Global_MAE'];r['hier_worse_fixed']=r['hierarchical_MAE']>r['fixed_MAE'];r['hier_harm_less_fixed']=r['hierarchical_harm_count']<r['fixed_harm_count'];r['hier_harm_equal_fixed']=r['hierarchical_harm_count']==r['fixed_harm_count']
        trade.append(r)
tr=pd.DataFrame(trade);tr.to_csv(OUT/'K5_MASTER_TRADEOFFS16.csv',index=False)
direction=[]
for method,g in pairs.groupby('method'):
    delta=g.mean_customer_difference_k5_minus_k3_mae
    direction.append({'method':method,'K5_MAE_lower':int((delta<0).sum()),'K5_MAE_higher':int((delta>0).sum()),'equal':int((delta==0).sum())})
pd.DataFrame(direction).to_csv(OUT/'K5_MASTER_K3_K5_DIRECTIONS.csv',index=False)
severe=c[c.method.str.endswith('hierarchical')&(c.gain_pct<=-5)][['model','method','customer','cluster','mae','global_mae','gain_pct']]
severe.to_csv(OUT/'K5_MASTER_HIER_SEVERE_CUSTOMERS.csv',index=False)
seed_severe=cs[cs.method.str.endswith('hierarchical')&(cs.gain_pct<=-5)][['model','method','seed','customer','cluster','mae','global_mae','gain_pct']]
seed_severe.to_csv(OUT/'K5_MASTER_HIER_SEED_SEVERE.csv',index=False)
ts=c[(c.model=='tsmixer')&(c.method=='l2sp_hierarchical')]
active_clusters=coef[(coef.model=='tsmixer')&(coef.method=='l2sp')&(coef.lambda_hierarchical>0)].cluster.tolist()
ts_active=ts[ts.cluster.isin(active_clusters)];ts_zero=ts[~ts.cluster.isin(active_clusters)]
test('TSMixer_zero_lambda_ties',ts_zero.mae,ts_zero.global_mae)
tsinfo={'active_clusters':active_clusters,'active_customers':len(ts_active),'lambda_zero_customers':len(ts_zero),'active_improved':int((ts_active.gain_pct>0).sum()),'active_harmed':int((ts_active.gain_pct<0).sum()),'active_tied':int((ts_active.gain_pct==0).sum()),'active_harm_rate':float((ts_active.gain_pct<0).mean()),'overall_harm_rate':float((ts.gain_pct<0).mean()),'structural_fallback_customers':0,'all_local_neural_fits_completed_as_recorded':True}
fixed=zz[zz.method.isin(['full_ft_fixed','l2sp_fixed'])]
k3zip=BASE/'restored/JEET Stage13 Final Pulication package - approved/JEET_R1_EWELD_K3_8MODEL_RESULT_20261205T115643895227Z_2e4dd70f29(1).zip'
k3prefix='repository/eweld/results/forecast_k3_8model_v1/runs/main_v1_826ed2c65a037a1f92bd7021/'
k3sha=hashlib.sha256(k3zip.read_bytes()).hexdigest()
test('original_K3_archive_identity',k3sha,'94bc9e05eec711ecba5ba460e2d9ab22f70df5fce40b463b3787e1a3594ab9fe')
with zipfile.ZipFile(k3zip) as z:
    k3c=pd.read_csv(z.open(k3prefix+'evaluation/CUSTOMER.csv'))
    k3s=pd.read_csv(z.open(k3prefix+'evaluation/SUMMARY_64.csv'))
    k3member_hashes={tail:hashlib.sha256(z.read(k3prefix+tail)).hexdigest() for tail in ['evaluation/CUSTOMER.csv','evaluation/SUMMARY_64.csv']}
test('original_K3_customer_count',len(k3c),9792)
j=pairc.merge(k3c,on=['model','method','customer'],suffixes=('','_origK3'),validate='one_to_one')
test('original_K3_customer_allmatched',len(j),9792)
for metric in ['mae','rmse','smape']:test('original_K3_customer_'+metric,j['k3_'+metric],j[metric])
test('original_K3_target_digest',j.key_target_digest,j.key_target_digest_origK3)
test('original_K3_target_count',j.target_count_per_seed,j.target_count_per_seed_origK3)
test('original_K3_cluster',j.k3_cluster,j.cluster)
j=pairs.merge(k3s,on=['model','method'],suffixes=('','_origK3'),validate='one_to_one')
for metric in ['mae','rmse','smape']:test('original_K3_summary_'+metric,j['mean_customer_k3_'+metric],j['mean_customer_'+metric])
for metric in ['mean_gain_pct','median_gain_pct','worst_gain_pct','negative_transfer_count','severe_negative_transfer_count','negative_transfer_rate','severe_negative_transfer_rate','improved_count','absolute_tie_count_all_customers','structural_fallback_customers']:
    test('original_K3_summary_'+metric,j['k3_within_partition_vs_Global_'+metric],j[metric])

facts={
 'row_counts':{k:len(v) for k,v in [('customer_seed',cs),('customer',c),('overall',s),('seed_summary',ss),('cluster_summary',cl),('paired_customer',pairc),('paired_summary',pairs),('target_bins',bins)]},
 'tradeoff_counts':{k:int(tr[k].sum()) for k in ['hier_better_Global','hier_worse_fixed','hier_harm_less_fixed','hier_harm_equal_fixed']},
 'K3_K5_directions':direction,
 'L2_lower_MAE_than_FT_by_stage':{st:int((wide['l2sp_'+st]<wide['full_ft_'+st]).sum()) for st in ['raw','fixed','hierarchical']},
 'L2_hier_lower_MAE_than_Scratch':int((wide.l2sp_hierarchical<wide.scratch).sum()),
 'hierarchical_annual_severe_cases':severe.to_dict('records'),
 'hierarchical_seed_severe_rows':len(seed_severe),
 'L2_hier_seed_severe_rows':int((seed_severe.method=='l2sp_hierarchical').sum()),
 'TSMixer':tsinfo,
 'calibration':{'cells':len(coef),'zero_lambda_cells':int((coef.lambda_hierarchical==0).sum()),'max_lambda':float(coef.lambda_hierarchical.max()),'minimum_training_n':int(coef.actual_local_train_n.min())},
 'fixed_zero_gap_fraction_range':[float(fixed.zero_gap_fraction.min()),float(fixed.zero_gap_fraction.max())],
 'neural_zero_sMAPE_contribution_range':[float(zz.smape_contribution.min()),float(zz.smape_contribution.max())],
 'neural_smape_all_above_naive24':bool((zz.total_smape_gap>0).all()),
 'fixed_all16_mae_lower_naive24':bool((s[s.method.isin(['full_ft_fixed','l2sp_fixed'])].mean_customer_mae<naive.mean_eligible_customer_mae.iloc[0]).all())
}
out={'status':'PASS' if all(x['passed'] for x in checks) else 'FAIL','check_groups':len(checks),'failed_checks':[x for x in checks if not x['passed']],'scope':'Direct recomputation of supplied metric sufficient statistics and K3 comparison; independently restored accepted original K3 identity and original production customer/summary values matched. Not raw NPZ/checkpoint replay or monthly-row analysis.','original_K3':{'file':k3zip.name,'sha256':k3sha,'production_prefix':k3prefix,'member_sha256':k3member_hashes},'facts':facts,'checks':checks}
(OUT/'K5_NUMERIC_MASTER_REVIEW.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
md=f'''# EWELD K5 수치 Master 독립 검산

기준일: 2026-12-06. 판정: **{out['status']}**, 검사 묶음 {len(checks)}개.

## 범위

제공된 CUSTOMER_SEED 29,376행의 오차합·제곱오차합·sMAPE합을 지표로 복원하고 CUSTOMER 9,792행의 세 seed 평균을 재집계했다. 전체64행, seed192행, cluster320행, K3–K5 고객9,792행/비교64행, target-bin960행과 seasonal16행의 산술을 직접 대조했다. 추가로 수용된 원K3 ZIP을 복원해 SHA256 `{k3sha}`를 확인하고 정확한 production run의 고객9,792행/전체64행과 현재comparison의K3값·risk·key_target_digest를 직접 대조했다. 모두 일치했다. 원 NPZ·checkpoint를 다시 열지 않았고 월별검토는 별도 Master 담당 범위다.

## 주요 결과

- FT/L2 16계열 모두 Hierarchical MAE<Global이고 Hierarchical MAE>Fixed다.
- Hierarchical의 Fixed 대비 악화 고객 수는 {facts['tradeoff_counts']['hier_harm_less_fixed']}계열에서 감소하고 {facts['tradeoff_counts']['hier_harm_equal_fixed']}계열에서 동일하다.
- K3→K5에서 Raw/Fixed FT 및 L2의 MAE는 각각8모델 모두 감소한다. Hierarchical은 FT3개 개선/5개 악화, L2 2개 개선/6개 악화다.
- L2의 FT 대비 MAE 우세 모델 수는 Raw {facts['L2_lower_MAE_than_FT_by_stage']['raw']}/8, Fixed {facts['L2_lower_MAE_than_FT_by_stage']['fixed']}/8, Hierarchical {facts['L2_lower_MAE_than_FT_by_stage']['hierarchical']}/8이다.
- L2 Hierarchical은 Scratch보다6/8모델의 MAE가 낮고 DLinear·PatchTST에서는 높다.
- **L2 Hierarchical의 연간3seed평균 severe=0은8모델에만 해당한다.** FT Hierarchical은 NLinear2고객 및 iTransformer1고객의 severe가 남는다. 따라서16계열 전체 severe0이라고 쓰면 안 된다.
- L2 Hierarchical의 개별seed severe는6행이며 iTransformer seed42·123에 각3고객이 남는다. 전체고객3seed평균0과 개별seed0은 다르다.
- TSMixer Hierarchical L2는 실제학습을 모두 완료한 후 λ=0인112고객이 Global과 같다. λ>0인 c1의41고객은35개 개선/6개 악화, 악화율14.634146%다. 이는 VEA 구조적fallback과 다른 경우다.
- 현재K5 neural64출력의sMAPE는 모두naive24보다 높다. Fixed16의0구간기여 차이는전체sMAPE격차의 {fixed.zero_gap_fraction.min()*100:.4f}–{fixed.zero_gap_fraction.max()*100:.4f}%다.

## 추가 실험 판단에 주는 의미

수치 불일치나 미완료 때문에 K5 재학습/Resume를 요구할 근거는 발견하지 않았다. K5의 raw/fixed 개선과hierarchical 혼재는 공개자료에서 관찰된 분할 민감도 및 정확도·위험 절충으로 보고할 수 있다. 월별 지원·잔여손해를 보충하려면 새모델보다 PC에 존재하는 월별기록의 소형요약을 회수하는 무학습 후속이 직접적이다. 현재자료만으로 모든월에서 severe가 없다고 주장할 수 없다.

## 부속 파일

- K5_NUMERIC_MASTER_REVIEW.json: 전체 검사 및 수치 사실
- K5_MASTER_TRADEOFFS16.csv:16계열 정확도·위험 비교
- K5_MASTER_K3_K5_DIRECTIONS.csv:K3/K5 방향 수
- K5_MASTER_HIER_SEVERE_CUSTOMERS.csv:연간3seed평균 severe 잔여고객
- K5_MASTER_HIER_SEED_SEVERE.csv:개별seed severe
- K5_MASTER_ZERO_GAP64.csv:현재K5 ZERO기여 분해

새 학습·예측·보정·p-value·CI를 생성하지 않았다.
'''
(OUT/'K5_NUMERIC_MASTER_REVIEW.md').write_text(md)
print(json.dumps({'status':out['status'],'checks':len(checks),'failed':out['failed_checks'],'facts':facts},ensure_ascii=False,indent=2))
