# 후속 작업 계약: EWELD 8모델의 최소 실제 학습부터 평가까지

상태: **IMPLEMENTATION_REQUIRED**. 이 문서는 실행기 구현 지시와 수용 기준이며, 완료된 학습 결과가 아니다. 메인 B5 작업을 재개하는 지시가 아니다.

## 1. 입력과 경로

- 현재 개인 PC `JEET_EWELD_SEPARATE_PREP_RESULT_*.zip`의 실제 환경·GPU·cohort·partition·source identity를 입력으로 사용한다.
- 코드 root는 `ROOT/eweld/code`, 데이터 `ROOT/eweld/inputs`, 결과 `ROOT/eweld/results`를 유지한다.
- 이전 B2/B3 학습 상태가 개인 PC에 없다는 전제로 새 run을 만든다. 과거 실험을 검증 없이 import하지 않는다.
- 원형 source는 vendor에서 byte-equal 보존한다. 새로운 구현은 `eweld/code`의 별도 adapter로 작성하고 원형 검사를 삭제해 통과시키지 않는다.
- 실제 학습은 사용자가 PowerShell만 실행하도록 단계별 launcher와 통합 launcher를 제공한다.

## 2. 전체 모델과 최소 순서

모델은 `dlinear`, `nlinear`, `tide`, `tsmixer`, `itransformer`, `patchtst`, `nbeats`, `nhits` 8개 전부다.

1. Native constructor/device probe 이후 소형 fixture에서 실제 forward·backward·save/load를 확인한다.
2. 실제 EWELD의 고정 approved window로 각 Global을 seed42에서 한 번씩 짧게 fit한다.
3. train 고객 수가 가장 큰 cluster 하나에서 Scratch, Full-FT, L2-SP를 모델별로 fit한다.
4. selection의 정확한 key와 target을 대조한 뒤 보정 파라미터·방법·lambda를 선택하고 잠근다.
5. 잠긴 설정으로 test를 예측하고 모든 공통 support의 key·target·finite prediction을 검증한다.
6. 고객/cluster macro와 tail·risk·zero 계열의 원 규약에 맞는 지표·감사 결과를 내보낸다.
7. seed42가 통과하면 K3 전체 또는 seed123/777로 확장한다. 추가 범위는 별도 profile이다.

## 3. 데이터와 native interface

- 준비된 hourly cache, 존재 mask, H504/h24, daily origin, cohort, W168, partition을 그대로 이용한다.
- native `NeuralForecast` 모델로 학습하며 다른 surrogate로 동작 결과를 대체하지 않는다.
- 원 KEPCO의 C 경로, 2024 validation bank, Stage06 승인 파일을 EWELD 입력으로 오해하지 않는다.
- B2 `MODELS`는 DLinear/NHITS이고 B3 predictor는 DLinear 전용이다. 이 제한을 단순 제거하는 수정은 수용하지 않는다.
- 각 모델의 내부 window 구성, scaling, availability mask, forecast horizon과 native prediction output을 fixture로 비교한다.
- TSMixer/iTransformer는 multivariate 고객 축·정렬·padding·mask를 모델별로 검증한다. 고정 고객 축에서 일부 고객의 missing target 처리와 shared support 정책을 사전에 정의하며 결과를 보고 임의로 support를 축소하지 않는다.
- 실제 클래스의 `hparams`/scaler metadata 사용을 확인한다. DLinear에 존재하지 않는 `scaler_type` 속성을 가정했던 과거 오류를 반복하지 않는다.

## 4. 학습·전이·L2-SP

- Global/Scratch/Full-FT/L2-SP 구분, 동일 seed, train/monitor 구분, best-state 선택을 유지한다.
- TSMixer/iTransformer의 Global→cluster에서는 n_series 변경으로 shape가 달라질 수 있다. 원형의 shape-compatible anchor 전이 규칙과 최소 numel 비율 0.5를 검토하여 명시하고, 누락·shape mismatch·이식 비율을 모두 기록한다.
- 다른 모델의 anchor transfer는 기대되는 strict 상태 검증을 유지한다. 각 job의 own best-state 복원은 strict하게 검증한다.
- L2-SP는 원형의 anchor-energy normalized equal-tensor 정의를 유지하며, 적용 tensor·anchor 해시·alpha·penalty 수치를 기록한다.
- engineering smoke는 alpha 하나와 짧은 cap으로 경로만 검증한다. 실제 development alpha 탐색·model selection과 구분한다.
- `max_steps`, 실제 종료 global_step, best_step, 조기 종료 사유, validation check 수, optimizer/scheduler 설정, batch 값, 시간·VRAM을 기록한다. `step=None` 로그만으로 완료를 인증하지 않는다.

## 5. 예산과 결과 계보

- 원 Global adaptive 후보 5000/7000/9000/10000과 Local 모델별 2000/3000/4000/4500의 출처를 유지한다.
- 짧은 smoke는 40~100-step 제안이며 실제 profile을 실행 전 고정한다. smoke 결과로 모델 성능 우열이나 수렴을 주장하지 않는다.
- cap·batch·alpha·seed·data·source 변경은 run identity에 반영한다. 과거에 존재하는 완료 state를 새 cap의 완료 결과로 표시하지 않는다.
- train, monitor, selection, test 접근을 action별로 기록한다. 이미 관측한 2021 시험 계보를 처음 공개되는 blind test로 기술하지 않는다.

## 6. PC 간 이동·재개

- 실행 identity는 source commit/dirty source hash, 실험 config hash, 준비/cohort/partition hash, software 버전과 seed/model/method/cluster를 포함한다.
- artifact lookup은 상대 경로로 하고 PC·GPU·실제 Python 절대경로는 runtime provenance에 둔다.
- 완료 marker는 weights/metadata/prediction의 내용 검증 후 마지막에 기록한다. 오류/부분 출력은 완료로 보지 않는다.
- 중간 checkpoint는 model/optimizer/scheduler/step/RNG/data state 등 필요한 전체 상태와 identity를 확인해야 resume 허용한다.
- 다른 GPU에서 bit-exact continuation을 약속하지 않는다. 완료 job 경계에서 옮겨 미완료 job을 진행하는 방식을 기본으로 한다.
- `WORK.lock`과 단일 GPU worker를 사용한다. 다른 PC가 같은 결과 tree에 동시에 쓰지 않도록 운영한다.
- 제한된 파일 sharing retry는 I/O에만 적용한다. native process crash나 과학적 검증 실패를 무한 재학습으로 숨기지 않는다.

## 7. 수용 기준과 필수 산출물

| 수용 항목 | 필요한 증거 |
|---|---|
| 모델 지원 | 8개 각각 실제 fit·예측·save/load fixture와 host 결과 |
| 데이터 일치 | 모든 split의 고정 key/target와 prediction의 정확한 대응 |
| Support | 예상 고객/cluster/window 수 대조, 누락 시 fail |
| 전이 | anchor SHA, shape compatibility, transferred numel/tensor 목록 |
| L2-SP | 원형 수식과 native gradient 경로·적용 값 |
| selection | test 사용 전 selection 결과·method/lambda lock |
| 평가 | 고객·cluster·전체 집계 일관성과 공통 support |
| 재개 | 중단 fixture, 완료 job 무재학습 재사용, identity mismatch 거부 |
| 이관 | source/data/config/완료 states의 SHA, target 환경 재점검 |
| 감사 | 실패·부분·완료 상태 구분, machine-readable manifest와 결과 ZIP |

필수 파일: `RUN_IDENTITY.json`, `ENVIRONMENT.json`, `JOB_PLAN.csv`, `JOB_STATUS.csv`, job별 `FIT_META.json`, best/full checkpoints, selection lock, prediction integrity report, metrics, `AUDIT_SUMMARY.json`, 단계별 console, 검토용 결과 ZIP.

소요 시간은 host 측정 전 고정하지 않는다. 단일 seed의 8 Global /32 one-cluster /80 K3(선택K가3일 때)와 240 three-seed의 범위를 혼동하지 않는다.

## V2 독립 작업공간 추가 조건

EWELD repo root는 D:\jeet_eweld, expected remote는 https://github.com/cute0prog/jeet-eweld.git 이다. tools와 eweld를 이 저장소 안에서 독립 관리한다. Python은 eweld/.venv_paper310만 사용하고 .local 설정은 PC별로 새로 기록한다. 준비 캐시는 eweld/cache, 결과는 eweld/results에 기록한다. Export/Import는 동일 EWELD HEAD/정확 해시 조건을 유지하고 VEA HEAD와 결합하지 않는다. 실제 학습 runner도 common.workspace_lock과 common.gpu_lease를 사용하며 VEA와 GPU 합산 1개 운영이 유지되는지 확인한다.
