from pathlib import Path
from collections import Counter
import csv, hashlib, json, zipfile

ROOT=Path('/workspace/scratch/068741234efc')
WORK=ROOT/'eweld_k5_master_review_20261206'
IN=WORK/'input'
OUT=WORK/'evidence'
OUT.mkdir(parents=True,exist_ok=True)
ZIP=ROOT/'upload/JEET_R1_EWELD_SPECTRAL_K5_MASTER_REVIEW_20261206_V1(1).zip'
MD=ROOT/'upload/JEET_R1_EWELD_SPECTRAL_K5_MASTER_REVIEW_20261206_V1(1).md'
SIDE=ROOT/'upload/JEET_R1_EWELD_SPECTRAL_K5_MASTER_REVIEW_20261206_V1.zip(1).sha256'

def sha(b):return hashlib.sha256(b).hexdigest()
def read(name):return json.loads((IN/name).read_text(encoding='utf-8'))
checks=[]
def check(name,ok,detail=None):
    checks.append({'check':name,'pass':bool(ok),'detail':detail})

ziphash=sha(ZIP.read_bytes())
check('zip_sidecar_sha256',ziphash==SIDE.read_text().split()[0])
with zipfile.ZipFile(ZIP) as z:
    check('zip_crc',z.testzip() is None)
    names=[n for n in z.namelist() if not n.endswith('/')]
    check('zip_unique_65_members',len(names)==len(set(names))==65)
    prefix=names[0].split('/')[0]+'/'
    manifest=read('HANDOFF_MANIFEST.json')
    rels={n[len(prefix):] for n in names}
    check('handoff_exact_members',rels=={x['path'] for x in manifest['files']}|{'HANDOFF_MANIFEST.json'})
    check('handoff_declared_64_payload',len(manifest['files'])==manifest['file_count_excluding_manifest']==64)
    for r in manifest['files']:
        b=z.read(prefix+r['path'])
        check('handoff_identity:'+r['path'],len(b)==r['bytes'] and sha(b)==r['sha256'])
        check('extraction_identity:'+r['path'],(IN/r['path']).read_bytes()==b)
check('standalone_report_identical',MD.read_bytes()==(IN/'01_COMPLETION_REVIEW_KO.md').read_bytes())

original=read('provenance/ORIGINAL_EXPORT_MANIFEST.json')
source_copy=read('review/SOURCE_COPY_VERIFICATION.json')
source_files={p.relative_to(IN).as_posix() for p in (IN/'source_evidence').rglob('*') if p.is_file()}
check('all36_source_copies_mapped',source_files=={r['path'] for r in source_copy['files']} and len(source_files)==36)
for r in source_copy['files']:
    b=(IN/r['path']).read_bytes();o=original['files'][r['original_zip_member']]
    check('source_manifest_identity:'+r['path'],len(b)==r['bytes']==o['bytes'] and sha(b)==r['sha256']==o['sha256'])

receipt=read('provenance/INPUT_RESULT.receipt.json')
audit=read('source_evidence/EXECUTION_AUDIT.json')
jobs=read('source_evidence/JOB_REGISTER.json')
run=read('source_evidence/RUN_STATUS.json')
train=read('source_evidence/TRAIN_DEV_STATUS.json')
cal=read('source_evidence/calibration/CALIBRATION.json')
support=read('source_evidence/evaluation/SUPPORT.json')
pair=read('source_evidence/K3_K5_TEST_SUPPORT_AUDIT.json')
metrics=read('source_evidence/evaluation/METRICS.json')
gate=read('source_evidence/TEST_RELEASE_GATE.json')
exefp='0afc08a3ce69144de16694357dc78f89e4d88151c7a84fa4bd129beea39e00bb'
check('execution_fingerprint',audit['execution_fingerprint']==receipt['execution_fingerprint']==pair['consumer_execution_fingerprint']==manifest['original_execution_fingerprint']==exefp)
check('original_result_identity_record',receipt['compressed_bytes']==108356423 and receipt['sha256']==manifest['original_result_sha256']==source_copy['original_archive_sha256']=='a0472d4c1c65e2dec4cb512a49ff71749b1ae313a1c4ae8f80cce5e6964f92d5')
check('execution_audit_receipt_sha',sha((IN/'source_evidence/EXECUTION_AUDIT.json').read_bytes())==receipt['source_execution_audit_sha256'])
check('run_status_complete',run['status']==train['status']==run['calibration_status']==run['evaluation_status']=='COMPLETE')
check('audit_record19_PASS',len(audit['checks'])==19 and all(x['status']=='PASS' for x in audit['checks']))
check('new_training_counts',train['completed_new_local_fits']==train['neural_fit_completed']==jobs['verified_fit_count']==audit['new_local_fits']==360)
check('imported_global_counts',train['Global_dependencies_imported']==jobs['historical_Global_dependencies_imported']==audit['imported_global_states']==24)
check('no_structural_fallback',train['structural_global_fallback']==jobs['structural_fallback_count']==audit['structural_global_fallback_count']==cal['structural_fallback_cell_count']==0)
check('logical_states384',len(jobs['rows'])==jobs['completed_logical_state_count']==train['completed_logical_states']==384)
check('no_current_failures',not train['failed_attempts_this_call'] and jobs['incomplete_count']==0 and not cal['prediction_failures'] and not support['prediction_failures'])

models=['dlinear','nlinear','tide','tsmixer','itransformer','patchtst','nbeats','nhits']
seeds=[42,123,777];counts=[41,41,36,18,20]
expected={(m,s,'global',None) for m in models for s in seeds}|{(m,s,method,c) for m in models for s in seeds for method in ['scratch','full_ft','l2sp'] for c in range(5)}
check('exact384_job_matrix',len(jobs['rows'])==len(expected) and {(r['model'],r['seed'],r['method'],r['cluster']) for r in jobs['rows']}==expected)
ae={x['job_id']:x for x in audit['job_evidence']}
fl={x['job_id']:x for x in cal['fit_lineage']}
for r in jobs['rows']:
    ident=r['job_id'];g=r['method']=='global'
    check('job_status:'+ident,r['status']==('IMPORTED_VERIFIED' if g else 'COMPLETE') and not r['global_fallback'] and not r['technical_only'])
    check('job_train_n:'+ident,r['actual_local_train_n']==(156 if g else counts[r['cluster']]))
    check('job_banks_recorded:'+ident,r['selection_bank_recorded'] and r['test_bank_recorded'])
    check('job_lineage_record:'+ident,r['fingerprint']==ae[ident]['fingerprint']==fl[ident]['job_fingerprint'] and r['best_state_sha256']==ae[ident]['best_state_sha256']==fl[ident]['best_state_sha256'])

check('calibration80',len(cal['cells'])==cal['expected_calibration_cells']==80)
check('calibration_exact_matrix',{(c['model'],c['method'],c['cluster']) for c in cal['cells']}=={(m,method,c) for m in models for method in ['full_ft','l2sp'] for c in range(5)})
check('calibration3seed_complete',all(c['status']=='COMPLETE' and c['completed_seed_count']==3 and c['expected_seeds']==seeds and not c['missing'] and c['actual_local_train_n']==counts[c['cluster']] for c in cal['cells']))
check('calibration_no_test_selection',cal['test_values_used'] is False and cal['test_performance_used_for_selection'] is False and cal['test_values_opened_by_this_operation'] is False)
check('coefficient_identity',cal['coefficient_fingerprint']==audit['calibration_fingerprint']==support['calibration_fingerprint']==metrics['calibration_fingerprint'])
check('evaluation_identity',metrics['evaluation_fingerprint']==audit['evaluation_fingerprint'])
check('evaluation_rows_complete',metrics['status']=='COMPLETE' and metrics['summary_actual_rows']==64 and metrics['seed_actual_rows']==192 and metrics['cluster_actual_rows']==320 and all(r['status']=='COMPLETE' for r in metrics['summary']))
check('pair_support_record_PASS',pair['status']=='PASS' and pair['verified_customers']==pair['expected_customers']==153 and pair['actual_origins_and_targets_compared'] is True and pair['actual_npz_bytes_rehashed'] is True and pair['support_intersection_or_customer_removal'] is False)
check('pair_support_file_sha',sha((IN/'source_evidence/K3_K5_TEST_SUPPORT_AUDIT.json').read_bytes())==support['k3_k5_exact_support_audit_sha256']==metrics['k3_k5_exact_support_audit_sha256'])
check('pair_evaluation_customer_target_digests',pair['customer_key_target_digests']==support['customer_key_target_digests'] and len(pair['customer_key_target_digests'])==153)
check('pair_evaluation_key_digest',pair['original_key_digest']==support['original_key_digest']==metrics['original_key_digest'])
check('pair_evaluation_cluster_mapping',pair['k5_customer_clusters']==support['expected_customer_clusters'])
check('153_exact_customer_IDs',set(pair['ordered_test_customers'])==set(pair['target_counts'])==set(support['expected_customer_clusters']) and len(pair['ordered_test_customers'])==153)
check('target_counts_full24',sum(pair['target_counts'].values())==1232640 and all(n%24==0 and n>0 for n in pair['target_counts'].values()))
check('zero_support_exclusions',support['original_quality_zero_role_window_customers']==['U123','U134','U245'] and not support['cohort_members_removed_for_model_failure'] and not support['primary_support_reduced_for_seasonal_missing_donors'])
check('test_binding384_unique',len(support['prediction_bank_bindings'])==len({r['job_id'] for r in support['prediction_bank_bindings']})==384)
check('dev_binding264_expected',len(cal['prediction_bank_bindings'])==264)
for r in support['prediction_bank_bindings']:
    j=next(x for x in jobs['rows'] if x['job_id']==r['job_id'])
    check('test_binding_lineage:'+r['job_id'],r['job_fingerprint']==j['fingerprint'] and r['best_state_sha256']==j['best_state_sha256'] and r['status']=='VERIFIED_MANIFEST')

evaluation_present=[]
for name,rec in metrics['files'].items():
    p=IN/'source_evidence/evaluation'/name
    if p.exists():
        check('evaluation_file_metadata:'+name,len(p.read_bytes())==rec['bytes'] and sha(p.read_bytes())==rec['sha256'])
        evaluation_present.append(name)
prod_prefix='repository/eweld/results/forecast_spectral_k5_v1/runs/main_v1_0afc08a3ce69144de1669435/'
monthly={name:{**metrics['files'][name],'present_in_handoff':(IN/'source_evidence/evaluation'/name).exists(),'present_in_original_compact_manifest':prod_prefix+'evaluation/'+name in original['files']} for name in ['MONTH_SUMMARY.csv','CUSTOMER_MONTH.csv','CUSTOMER_MONTH_SEED.csv']}
omitted=receipt['omitted_text_evidence']
for name in ['MONTH_SUMMARY.csv','CUSTOMER_MONTH.csv']:
    rec=original['files'][prod_prefix+'evaluation/'+name]
    check('monthly_existing_original_metadata:'+name,rec['bytes']==monthly[name]['bytes'] and rec['sha256']==monthly[name]['sha256'])
check('monthly_seed_omission_recorded',len(omitted)==1 and omitted[0]['path'].endswith('evaluation/CUSTOMER_MONTH_SEED.csv') and omitted[0]['bytes']==104582336 and omitted[0]['reason']=='COMPACT_TEXT_SIZE_LIMIT')

original_path=WORK/'restored/JEET Stage13 Final Pulication package - approved/JEET_R1_EWELD_SPECTRAL_K5_RESULT_20261206T044629047153Z_4f7e8dd4ed.zip'
check('restored_original_size_sha256',original_path.stat().st_size==receipt['compressed_bytes'] and sha(original_path.read_bytes())==receipt['sha256'])
with zipfile.ZipFile(original_path) as z:
    check('restored_original_member_count',len(z.infolist())==21016)
    check('captured_original_manifest_byte_identity',z.read('EXPORT_MANIFEST.json')==(IN/'provenance/ORIGINAL_EXPORT_MANIFEST.json').read_bytes())
    for r in source_copy['files']:
        check('source_direct_original_member_bytes:'+r['path'],z.read(r['original_zip_member'])==(IN/r['path']).read_bytes())
    for name in ['MONTH_SUMMARY.csv','CUSTOMER_MONTH.csv']:
        info=z.getinfo(prod_prefix+'evaluation/'+name)
        check('restored_monthly_member_size:'+name,info.file_size==monthly[name]['bytes'])
        monthly[name]['recovered_original_archive_available']=True

result={
 'status':'PASS' if all(c['pass'] for c in checks) else 'FAIL',
 'checks':len(checks),'failures':[c for c in checks if not c['pass']],
 'input':{'name':ZIP.name,'bytes':ZIP.stat().st_size,'sha256':ziphash},
 'direct_scope':{'handoff_members':65,'manifest_payloads_verified':64,'source_copies_against_original_manifest':36,'standalone_md_identical':True,'run_status':'COMPLETE','local_complete':360,'historical_global_imported':24,'logical_states':384,'fallbacks':0,'calibration_cells':80,'evaluation_rows':{'overall':64,'seed':192,'cluster':320},'test_customers':153,'test_targets_per_seed':1232640,'test_cluster_counts':dict(Counter(pair['k5_customer_clusters'].values())),'monthly_supported_customer_counts':{k:len(v) for k,v in support['expected_month_customers'].items()}},
 'reported_not_independently_repeated':{
  'original_compact_bytes':108356423,'original_compact_sha256':receipt['sha256'],'original_compact_all21015_payload_sha_crc':'full archive byte size/hash, EXPORT_MANIFEST bytes, and36included source member bytes independently verified; all21015 member SHA/CRC audit remains specialist reported, not repeated',
  'PARTIAL_to_COMPLETE_binary_comparison':'specialist record comparison only; prior PARTIAL archive not opened here',
  'actual_npz_key_target_binary_verification':'execution audit reports performed on PC; Master compared audit digests and supplied support only',
  'full_source_runtime_binary_or_checkpoint_rehash':'not performed; byte payloads absent',
  'new_fit_predict_CI_p':'none'
 },
 'monthly_evidence_gap':monthly,
 'monthly_followup_recommendation':'Root가 원 final ZIP을 복원하여 MONTH_SUMMARY/CUSTOMER_MONTH를 이번 Master 턴에서 직접 분석한다. 이 두 자료를 사용자/전담에게 다시 수집 요청할 필요가 없다. CUSTOMER_MONTH_SEED는 원compact에서 생략됐으므로 월별 개별seed세부까지 필요할 때만 원PC파일의 무학습 요약/압축전달이 필요하다. 연간 K5 수용은 유지하며 새 학습/예측은 필요하지 않다. 월별 수치 분석의 실제 결과는 root의 별도 산출물을 참조한다.',
 'checks_detail':checks
}
(OUT/'K5_INTEGRITY_MASTER_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

rows='\n'.join(f"| {name} | {r['rows']:,} | {r['bytes']:,} | {'있음' if r['present_in_handoff'] else '없음'} | {'있음' if r['present_in_original_compact_manifest'] else '없음'} |" for name,r in monthly.items())
report=f'''# EWELD K5 Master 무결성·완료·지원 검토

기준일: 2026-12-06, Asia/Seoul

## 판정

**{result['status']} — {len(checks):,}개 파일·기록·관계 검사를 통과했다.** 수신 handoff의 무결성과 포함 실행·보정·평가 기록의 일관성을 확인했다. 현재 결과를 완료하기 위한 추가 학습이나 Resume가 필요하다는 근거는 없다.

## 직접 검토한 내용

- 수신 ZIP: {ZIP.stat().st_size:,} bytes, SHA256 `{ziphash}`. 첨부 sidecar와 일치.
- ZIP 65개 항목의 CRC, handoff manifest의64 payload 해시·크기와 정확한 목록을 확인했다.
- 별도 첨부 MD는 ZIP 보고서와 동일한 bytes다.
- source_evidence 36파일을 포함된 원 export manifest의 정확한 member/해시·크기와 대조했다.
- 후속으로 복원된108,356,423-byte 원 final ZIP의전체파일 SHA를확인했고, 원 EXPORT_MANIFEST와복사36파일의실제member bytes도직접대조했다. 선택한37 member를읽을때의CRC까지검사된다.
- JOB_REGISTER의 정확한384 상태행을 model/seed/method/cluster 행렬로 확인했다. **신규local360 COMPLETE + 과거Global24 IMPORTED_VERIFIED**이며 구조적fallback은0이다.
- 모든 상태의 train n, audit/calibration에 연결된 fingerprint·best-state 식별자, selection/test bank 기록을 대조했다.
- DEV80셀은3seed COMPLETE이며 실제TRAIN n41/41/36/18/20을 사용한다. 선택에 TEST 성능을 사용하지 않았다는 기록과 coefficient fingerprint 연결이 일치한다.
- TEST384개 bank binding은 각 job fingerprint/best-state 기록과 연결된다. 전체64/seed192/cluster320행의 COMPLETE 기록을 확인했다.
- K3/K5 지원감사 파일의153고객별 target/key digest, 전체 key digest, target 수 및 군집 배정이 최종 evaluation SUPPORT와 일치한다. target은seed당1,232,640개다.
- TEST 군집 크기는40/41/35/17/20이다. U123·U134·U245의원품질0-window 제외와모델실패별추가제외없음 기록을 구분했다.

## 직접 반복하지 않은 범위

현재 첨부는약7.19MB handoff다. 이후 원 final ZIP도복원하여 전체압축파일 SHA와원manifest·선택36소스파일의실제bytes를직접확인했다. 다만 **원 compact ZIP의21,015 payload 모두에대한 개별 SHA/CRC 검사**를다시반복한것은아니다. 이전 PARTIAL→최종 COMPLETE 사이의380기존상태·예측 bank 보존 비교는이전PARTIAL이없는현재검토에서포함보고서에근거한다.

실제 NPZ의 origins/targets를 PC에서 대조했다는 감사 기록은 확인했지만, Master가 없는 NPZ나 full checkpoint를 다시 연 것은 아니다. current_source_equals_frozen PASS 또한 실행 감사의 기록이며, 현재 handoff에서 전체 소스를 직접 재해시한 것으로 확대하지 않는다. 추가학습·예측·CI·p-value는수행하지않았다.

## 월별 자료의 누락과 가장 가벼운 후속 작업

| 파일 | 기록 행 수 | 크기(bytes) | 이번 handoff | 원 compact manifest |
|---|---:|---:|---|---|
{rows}

**월별 요약과고객별3seed평균자료는이미생성되어 원compact에있으며, Root가그원ZIP을복원해이번턴에서직접분석하기로했다.** 104,582,336-byte CUSTOMER_MONTH_SEED만 원compact의텍스트크기제한으로생략되었다. handoff에앞의두파일이없다는이유로사용자에게다시수집하거나새실험을요청할필요는없다.

이는연간K5결과수용을막는오류가아니다. 연간Hierarchical severe0을월별무위험으로확장하지않도록기존파일을활용한 R4.7용무학습분석이적절하다.

1. 복원한기존 MONTH_SUMMARY.csv를사용한다.
2. 복원한기존 CUSTOMER_MONTH.csv에서 월별negative/severe 대상수·대상ID·worst gain과 K3/K5 변화표를분석한다. TRAIN·TEST 지원정의와3seed고객평균집계는변경하지않는다.
3. seed별월위험까지필요하면PC에있는 CUSTOMER_MONTH_SEED를읽어작은요약/예외표를만들거나 gzip/sidecar로전달한다.
4. 월별자료를만들기위해추가학습·예측·환경변경을요구하지않는다. 원예측캐시도재생성할필요가없다.

월별지원고객수는1–12월153/153/152/151/149/145/141/137/135/133/126/126이다. 월별NTR을153고정분모로계산하면안된다. 원고에는이번연간/seed/cluster검토와root의월별무학습수치분석결과를각각실제완료범위로연결한다.

## 근거

`HANDOFF_MANIFEST.json`, `provenance/ORIGINAL_EXPORT_MANIFEST.json`, `review/SOURCE_COPY_VERIFICATION.json`, `source_evidence/JOB_REGISTER.json`, `EXECUTION_AUDIT.json`, `K3_K5_TEST_SUPPORT_AUDIT.json`, `calibration/CALIBRATION.json`, `evaluation/SUPPORT.json`, `evaluation/METRICS.json`, `provenance/INPUT_RESULT.receipt.json`.
'''
(OUT/'K5_INTEGRITY_MASTER_REVIEW.md').write_text(report,encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['checks_detail']},ensure_ascii=False,indent=2))
