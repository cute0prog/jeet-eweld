# EWELD K3 sMAPE 무학습 진단

## 상태와 해석 범위

이 보고서는 저장된 예측 배열과 승인된 target/seasonal donor를 읽어 작성했다. 모델 fit 0회, model.predict 0회, 원자료·K3 결과 변경 0회다. Fixed/Hierarchical은 기존 DEV 계수를 사용한 동일 산식으로 복원했다.

기존 64개 신경망 출력과 모델별로 반복 표기한 16개 seasonal 기준선, 전체 153개 고객·3 seed의 원 지표를 검산했다. 중복 표기한 naive 16행은 새로운 16개 학습 모델이 아니다.

진단 fingerprint: `ac3b7172f07ad3226259674ec3864d420a1b85a4722582876c8d82f1fb702efd`

## 지표 검산

전체 80개 요약 검산 상태: **PASS**. 수치 허용오차는 rtol=1e-10, atol=1e-9이며 키·target·고객 수는 정확 일치를 요구한다.

| 모델 | L2-SP Fixed MAE (kWh) | L2-SP Fixed sMAPE (%) | 24h naive sMAPE (%) |
|---|---:|---:|---:|
| dlinear | 55.331385 | 75.321294 | 28.489367 |
| nlinear | 54.859270 | 75.259474 | 28.489367 |
| tide | 52.629814 | 73.104136 | 28.489367 |
| tsmixer | 54.985050 | 73.440406 | 28.489367 |
| itransformer | 55.997842 | 74.253489 | 28.489367 |
| patchtst | 58.104324 | 76.634497 | 28.489367 |
| nbeats | 57.171455 | 71.615366 | 28.489367 |
| nhits | 57.171661 | 71.746540 | 28.489367 |

## target 구간과 기여

작은 양수는 고객별 released TRAIN 2018–2019 양수값의 linear P10 이하로 고정했다. TRAIN 양수가 없으면 threshold=null, 작은 양수 구간=N/A이며 TEST의 양수 target은 그 외 양수로 유지했다. TEST로 기준을 추정하거나 0·음수·불리한 고객을 제거하지 않았다.

원 고객·seed 전체 target 수를 분모로 bin별 오차합을 나누고, seed를 동일 가중한 뒤 고객을 동일 가중했다. 따라서 MAE/sMAPE 기여 합은 원 전체 지표로 돌아온다. bin 안의 평균은 별도 설명용 열이다. RMSE는 고객·seed별 제곱근을 먼저 취하는 원 순서를 유지하며 bin RMSE를 더하지 않는다.

고객 동일 가중 기준 정확한 0 target 비율은 21.415062%다. 이 수치는 업체별 관측 수가 다른 전체 행 pooling 비율과 구별한다.

`TARGET_BIN_GAP_VS_NAIVE.csv`에서 양수 기여는 naive보다 큰 오차를 뜻한다. prediction sign별 행은 모델마다 다른 예측 부호로 나뉘므로 서로 같은 행의 조건부 비교로 해석하지 않는다. headline gap은 target bin별로 세 예측 부호를 먼저 합했다.

## 24h naive가 정확했던 네 고객의 원 target 사실

| 고객 | 사실 분류 | target 수 | 정확한 0 | 음수 | 최솟값 | 최댓값 |
|---|---|---:|---:|---:|---:|---:|
| U89 | ALL_ZERO | 8760 | 8760 | 0 | 0 | 0 |
| U117 | ALL_ZERO | 6744 | 6744 | 0 | 0 | 0 |
| U121 | ALL_ZERO | 8760 | 8760 | 0 | 0 | 0 |
| U209 | ALL_ZERO | 8760 | 8760 | 0 | 0 | 0 |

분류는 원 승인 TEST target의 수치적 사실이다. 정확한 계측, 휴업, 결손 또는 원인의 증명으로 확대하지 않는다. 단순히 naive MAE=0이라는 이유로 모든 target이 0이라고 판정하지 않았다.

## TSMixer와 시기·seed 정보

`TSMIXER_TRANSFER_AND_SHRINKAGE.csv`는 18개 전이 학습의 numel 전이 비율·λ와 실제 TEST 예측의 Global 동일성을 연결한다. 계수와 동일 예측이라는 관측 사실은 확인하지만 부분 전이가 성능 차이의 유일 원인이라고 단정하지 않는다.

`SOURCE_MONTH_SUMMARY.csv`, `SOURCE_SEED_SUMMARY.csv`, `SOURCE_CLUSTER_SUMMARY.csv`는 승인된 기존 표를 byte 단위로 재사용했다. 월별 유효 고객 수와 seed별 예외는 그 표를 함께 검토한다. 이번 진단이 월별 전체 배열을 새로 재평가한 것은 아니다.

## 다음 작업

현재 결과는 이미 관측한 2021 TEST의 사후 외부 검증이다. 오차 설명만으로 수용된 K3 결과를 취소하거나 K5 결과로 교체하지 않는다. 실제 키·target·지표 불일치는 별도 오류로 기록하고 그 범위를 먼저 확인한다.

다음 Spectral K5는 별도 Plan 명령으로 준비한다. 저장 seed42의 41/41/36/18/20 배정을 사용하고, Global 24개의 호환성을 확인한 뒤 새 Local 360 fit을 계획한다. 이 도구는 K5 학습을 실행하지 않는다.
