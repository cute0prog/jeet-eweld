from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path('/workspace/scratch/068741234efc/eweld_k5_master_review_20261206')
OUT=ROOT/'evidence';OUT.mkdir(exist_ok=True)
checks=[];frames={};summaries={}
def check(name,condition,detail=None):
    checks.append({'check':name,'pass':bool(condition),'detail':detail})
    if not condition:raise AssertionError(name)

for scope in ['K3','K5']:
    c=pd.read_csv(ROOT/f'monthly_source/{scope}/evaluation/CUSTOMER_MONTH.csv')
    s=pd.read_csv(ROOT/f'monthly_source/{scope}/evaluation/MONTH_SUMMARY.csv')
    frames[scope]=c;summaries[scope]=s
    check(scope+'_customer_month_count',len(c)==108864,len(c))
    check(scope+'_summary_count',len(s)==768,len(s))
    check(scope+'_all_complete',c.status.eq('COMPLETE').all() and c.seeds_complete.eq(3).all() and s.status.eq('COMPLETE').all())
    check(scope+'_no_duplicate_keys',not c.duplicated(['model','method','customer','period']).any())
    check(scope+'_finite_gains',np.isfinite(c.gain_pct).all())
    check(scope+'_gains',np.allclose(100*(c.global_mae-c.mae)/c.global_mae,c.gain_pct,rtol=1e-10,atol=1e-10))
    for key,g in c.groupby(['model','method','period'],sort=False):
        row=s[(s.model==key[0])&(s.method==key[1])&(s.period==key[2])].iloc[0]
        calc={
            'mean_customer_mae':g.mae.mean(),'mean_customer_rmse':g.rmse.mean(),'mean_customer_smape':g.smape.mean(),
            'negative_transfer_count':int((g.gain_pct<0).sum()),'severe_negative_transfer_count':int((g.gain_pct<=-5).sum()),
            'improved_count':int((g.gain_pct>0).sum()),'risk_customer_count':len(g),
            'negative_transfer_rate':(g.gain_pct<0).mean(),'severe_negative_transfer_rate':(g.gain_pct<=-5).mean(),
            'mean_gain_pct':g.gain_pct.mean(),'median_gain_pct':g.gain_pct.median(),'worst_gain_pct':g.gain_pct.min()
        }
        check(scope+'_aggregate_'+'_'.join(key),all(np.isclose(v,row[k],rtol=1e-10,atol=1e-10) for k,v in calc.items()))

keys=['model','method','customer','period']
a=frames['K3'].set_index(keys).sort_index();b=frames['K5'].set_index(keys).sort_index()
check('paired_monthly_identical_keys',a.index.equals(b.index))
for field in ['target_count_per_seed','origin_count_per_seed','key_target_digest','global_mae']:
    check('paired_monthly_'+field,a[field].equals(b[field]))
global_cols=['mae','rmse','smape','gain_pct']
check('Global_monthly_metrics_identical',a.xs('global',level='method')[global_cols].equals(b.xs('global',level='method')[global_cols]))

support=summaries['K5'].query("model=='dlinear' and method=='global'")[['period','complete_customers']].sort_values('period')
support.to_csv(OUT/'K3_K5_MONTHLY_SUPPORT.csv',index=False)
hi=[];severe=[];overview=[]
for scope,c in frames.items():
    h=c[c.method.isin(['full_ft_hierarchical','l2sp_hierarchical'])].copy()
    v=h[h.gain_pct<=-5].copy();v.insert(0,'partition',scope);severe.append(v)
    s=summaries[scope]
    hs=s[s.method.isin(['full_ft_hierarchical','l2sp_hierarchical'])].copy();hs.insert(0,'partition',scope);hi.append(hs)
    for (model,method),g in h.groupby(['model','method']):
        sg=s[(s.model==model)&(s.method==method)]
        neg=g[g.gain_pct<0];sev=g[g.gain_pct<=-5]
        worst=g.loc[g.gain_pct.idxmin()]
        overview.append({'partition':scope,'model':model,'method':method,'customer_month_count':len(g),
                         'negative_customer_month_cases':len(neg),'negative_unique_customers':neg.customer.nunique(),
                         'severe_customer_month_cases':len(sev),'severe_unique_customers':sev.customer.nunique(),
                         'months_with_severe':sev.period.nunique(),'max_monthly_negative_rate':sg.negative_transfer_rate.max(),
                         'max_monthly_severe_rate':sg.severe_negative_transfer_rate.max(),
                         'worst_month_gain_pct':worst.gain_pct,'worst_customer':worst.customer,'worst_period':worst.period,
                         'worst_global_mae_kWh':worst.global_mae,'worst_method_mae_kWh':worst.mae,
                         'worst_absolute_mae_increase_kWh':worst.mae-worst.global_mae})
pd.concat(hi).to_csv(OUT/'K3_K5_HIER_MONTHLY_SUMMARY.csv',index=False)
sv=pd.concat(severe);sv.to_csv(OUT/'K3_K5_HIER_MONTHLY_SEVERE_CASES.csv',index=False)
ov=pd.DataFrame(overview);ov.to_csv(OUT/'K3_K5_HIER_MONTHLY_RISK_OVERVIEW.csv',index=False)
scope_summary={}
for scope in ['K3','K5']:
    scope_summary[scope]={}
    for method in ['full_ft_hierarchical','l2sp_hierarchical']:
        g=sv[(sv.partition==scope)&(sv.method==method)]
        scope_summary[scope][method]={'severe_model_customer_month_cases':len(g),'unique_customers':g.customer.nunique(),'unique_model_customer_pairs':len(g[['model','customer']].drop_duplicates()),'models':sorted(g.model.unique().tolist())}
result={'status':'PASS','checks_count':len(checks),'scope':'Reaggregate existing customer three-seed monthly means; no original predictions/checkpoints, no customer-month-seed file, no new fit/predict or CI/p.',
        'source':'Restored original production K3 and finalK5 compact archives; separate extraction provenance records exact members.',
        'monthly_customers':support.to_dict('records'),'risk_summary':scope_summary,'checks':checks}
(OUT/'K3_K5_MONTHLY_MASTER_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
lines=['# EWELD K3–K5 월별 위험 보완 검토','',
       '기존 원 결과 ZIP에서 production MONTH_SUMMARY.csv 및 CUSTOMER_MONTH.csv를 회수해 재집계했다. 새 학습·예측·보정·p-value·CI는 수행하지 않았다.',
       '',f'- 검사 {len(checks)}개 PASS. 각 분할의 고객×방법×모델×월108,864행에서 월요약768행을 재집계했다.',
       '- K3/K5의 대상·월·모델·방법 키, target 수, origin 수, key_target_digest 및 Global MAE가 동일하다. 실제 원 prediction array에서 key를 새로 생성한 것은 아니다.',
       '- 고객별 세 seed 평균의 월별 결과이며, 누락된104MB CUSTOMER_MONTH_SEED 파일을 복원하거나 모든 개별seed·월위험을 새로 검증한 것은 아니다.',
       '- 월별 분모는153/153/152/151/149/145/141/137/135/133/126/126이다. 153을 모든 월의 위험률 분모로 고정하지 않는다.',
       '', '## 결과', '',
       '| 분할 | 방법 | severe 모델·고객·월 조합 | 고유 고객 수 |',
       '|---|---|---:|---:|']
for scope in ['K3','K5']:
    for method in ['full_ft_hierarchical','l2sp_hierarchical']:
        q=scope_summary[scope][method];lines.append(f"| {scope} | {method} | {q['severe_model_customer_month_cases']} | {q['unique_customers']} |")
lines+=['','조합 수는 동일 고객의 모델·월 반복을 포함하므로 독립 고객 수나 유의성으로 해석하지 않는다. 전체기간 severe=0이어도 월별 severe가 존재한다. K5 L2의 월별 severe 감소 방향은 기술적 관찰이며 K5가 모든 고객·모델에서 안전하다는 뜻이 아니다.',
        '', '## K5 L2-SP Hierarchical 모델별 월별 severe', '', '| 모델 | severe 고객·월 조합 | 고유 고객 | 최악 gain(%) | 최악 경우 Global MAE(kWh) | 절대 MAE 증가(kWh) |', '|---|---:|---:|---:|---:|---:|']
for _,q in ov[(ov.partition=='K5')&(ov.method=='l2sp_hierarchical')].iterrows():
    lines.append(f"| {q.model} | {q.severe_customer_month_cases} | {q.severe_unique_customers} | {q.worst_month_gain_pct:.6f} | {q.worst_global_mae_kWh:.8f} | {q.worst_absolute_mae_increase_kWh:.8f} |")
lines+=['','## 후속 판단','','원래 존재하던 월별 결과는 이번 Master 검토에서 회수·정리했다. 이 자료를 다시 생성하기 위한 GPU 학습이나 B 전담 재수집을 선행조건으로 둘 필요는 없다. 극소 Global MAE에서 큰 상대 gain이 나오는 사례는 절대 MAE와 함께 제시하고 공식 상대 위험 정의는 유지한다.',
        '', '원자료 identity는 monthly_source/EXTRACTION_PROVENANCE.json에 기록했다. 전달 패키지에는 소형 월별 요약·위험 사례·검산을 포함하고40MB 고객월 CSV 전체를 중복 포함할 필요는 없다.']
(OUT/'K3_K5_MONTHLY_MASTER_REVIEW.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False,indent=2))
print(ov[(ov.partition=='K5')&(ov.method=='l2sp_hierarchical')].to_string(index=False))
