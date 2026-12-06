# EWELD size-factor-one 도구: 수치 정의와 소형 검증

기준일: 2026-12-06 (Asia/Seoul)

## 1. 직접 확인한 원 소스

Master 전달 ZIP의 다음 파일을 읽었다.

- `source_code_reference/K3/eweld/code/jeet_forecast_v1/statistics.py`
- `source_code_reference/K5/eweld/code/jeet_forecast_k5_v1/statistics.py`
- 양쪽 `evaluation.py`
- K3/K5 `EXECUTION_CONTRACT.json`, `calibration/COEFFICIENTS.csv`
- `source_records/monthly/K3_MONTH_SUMMARY.csv`
- `evidence/K3_K5_MONTHLY_SUPPORT.csv`

K3와 K5의 `statistics.py`는 모두 46,357 bytes이며 SHA256이 다음과 같이 같다.

`e55a5600ea20e02c31d03678911ce5aaea6b28753279a5c777324a0b8a573f37`

도구의 `source_statistics.py`는 이 파일을 변경 없이 포함한다. `compute.py`는 이 모듈의 `canonical_block`, `blend_predictions`, `prediction_metrics`, `gain_fields`, `score_customer_block`, `_risk`를 직접 사용한다. 계산 모듈에 Torch, 모델 복원, fit, forward, CUDA 또는 군집화 호출은 없다.

## 2. Pointwise 재혼합과 원 결과 재구성

새 변형의 예측은 원 함수의 연산 순서 그대로 계산한다.

`global + lambda_size1 * (local_raw - global)`

원 `blend_predictions`는 두 배열을 float64로 변환한 후 위 식을 계산한다. 계수가 0 또는 1일 때도 별도의 clipping이나 임의의 다른 연산 순서로 대체하지 않는다. 실제값과 예측값이 모두 유한하고 shape가 같아야 하며, 승인 target을 삭제하지 않는다.

같은 고객·모델·seed에 대해 원 `score_customer_block`을 원 fixed 및 hierarchical 계수로 호출한다. Scratch는 이번 절제에 필요하지 않아 원 함수의 Scratch 결과 행만 제외한다. 재구성되는 원 결과는 다음 일곱 가지다.

- Global
- Full FT raw / fixed / hierarchical
- L2-SP raw / fixed / hierarchical

일곱 경로의 연간 및 해당 고객에게 승인 target이 있는 월별 점수를 반환한다. Coordinator가 이 기록을 기존 PC의 공식 연간·월별 평가와 대조한다. 이 검증을 통해 혼합 방향과 저장된 raw 배열의 의미를 확인한다. 새로운 size1 결과를 기존 summary MAE의 선형 결합으로 만들지 않는다.

## 3. 평가 정의와 표의 의미

MAE·RMSE·sMAPE의 점별 계산은 원 `prediction_metrics`를 그대로 사용한다. sMAPE 식은 `200*abs(y-p)/(abs(y)+abs(p))`, `0/0=0`이며 epsilon·clipping을 추가하지 않는다.

집계 순서는 다음과 같다.

1. 고객×seed별로 모든 승인 target에서 지표를 계산한다.
2. 고객별로 선언된 seed 42/123/777의 지표를 동일 가중 평균한다.
3. 해당 평가 범위의 고객들을 동일 가중 평균한다.

예측을 먼저 seed 간 평균하는 ensemble은 수행하지 않는다. 고객 상대 gain 평균과 전체 평균 MAE의 비율 감소율은 별도의 열로 제공한다. NTR은 `gain<0`, severe NTR은 `gain<=-5`이다. Global MAE가 0인 상대 gain은 원 정의대로 null이며, 절대 MAE 증가와 absolute harm은 보존한다.

각 새 고객 행에는 다음 비교값을 별도 열로 둔다.

- Global, raw, fixed, official hierarchical의 MAE·RMSE·sMAPE
- 원 fixed·hierarchical 계수와 새 size1 계수
- 계수 양수 여부, Global과 실제 새 예측의 일치 여부, MAE 동률 여부
- fixed 및 official hierarchical 대비 새 결과의 절대 MAE 차이와 고객별 상대 gain

`method`는 `full_ft` 또는 `l2sp`이고 `analysis_variant='size_factor_one'`으로 기존 산출과 구분한다. 원 재구성 행은 `full_ft_hierarchical` 등 기존 method 이름을 유지한다.

월별 집계는 frozen monthly support의 고객 목록을 사용한다. 성공한 행의 합집합으로 분모를 축소하지 않는다. 승인된 원 TEST에서 월별 고객 수는 153/153/152/151/149/145/141/137/135/133/126/126이다. K3/K5 고객 소속은 다르지만 정확한 customer/origin/target digest가 같은지 추가로 대조한다.

## 4. 부분 완료와 위험 사례 보존

일부 seed나 고객의 행이 없으면 선언된 전체/seed/cluster/month 행은 유지하고 필수 점수를 null로 둔다. 가용 고객만의 값에는 diagnostic 명칭을 붙인다. 연간 요약이 완결되어도 월별 필수 요약이 누락되면 aggregate 상태는 PARTIAL이다.

월별 심한 악화 사례는 size1, official hierarchical 또는 fixed 중 어느 하나라도 severe인 **전체 합집합**을 반환한다. 각 행에 어떤 변형이 severe인지 bool 및 `severe_variants`를 명시한다. 동일 정책으로 개별 seed×월 사례도 전부 보존하며 top-N 또는 크기에 따른 임의 삭제를 하지 않는다. 이 사례표의 행 수를 size1의 severe 고객 수와 혼동하지 않도록 각 변형의 위험 수는 summary에 따로 산출한다.

## 5. 구현 인터페이스

`score_block(partition, model, seed, customer, cluster, origins, y, global_pred, full_ft_raw, l2sp_raw, coefficients)`

반환 키:

- `customer_seed`: 새 size1 두 방법의 연간 scalar 행.
- `customer_month_seed`: 새 size1 두 방법의 월별 scalar 행.
- `official_reconstruction`: 원 일곱 경로의 연간 scalar 행.
- `official_month_reconstruction`: 원 일곱 경로의 월별 scalar 행.

`aggregate_records(customer_seed_rows, monthly_rows, expected_ids, monthly_support, models=MODELS)`

`expected_ids`는 `{partition: {customer: cluster}}`, `monthly_support`는 `{partition: {YYYY-MM: [customer, ...]}}`이다. Coordinator가 partition/model별로 처리해 메모리를 제한할 수 있다. 전체 행 수는 production 전체 matrix에서 summary32, seed96, customer4896, customer_seed14688, cluster128이 된다. 추가 월별 요약은384행, 고객별 월평균은54,432행이 기대된다.

## 6. 수행한 기술 검증과 한계

CPU 소형 fixture에 대한 `unittest` **13건 PASS**:

1. 원 함수의 연간·월별 일곱 재구성 경로와 값·digest의 동일성.
2. MAE 선형 결합으로는 얻을 수 없는 pointwise 혼합 반례.
3. 지표의 seed 평균과 예측 ensemble의 차이.
4. 고객별 동일 가중 및 월별 변동 분모.
5. 누락 seed에서 primary null과 matrix 행 유지.
6. 연간 완료가 월별 누락을 숨기지 않는지.
7. Global MAE=0일 때 상대 gain null 및 절대 harm 보존.
8. λ=0 경로와 CSV bool round-trip.
9. 같은 target 수여도 digest가 다르거나 행이 중복되면 거부.
10. nonfinite·잘못된 shape·미선언 seed의 거부.
11. 모든 월별/seed별 severe 사례 보존.
12. 고객 gain 평균과 평균 MAE 비율의 차이.
13. severe 경계 −5%의 포함 규칙.

이 시험은 현재 빌드 호스트의 CPU Python에서 실행했다. **Windows PowerShell 실행, 사용자 PC의 전체 NPZ 읽기, 전체 size1 성능 평가의 완료를 뜻하지 않는다.** 실제 production 값은 도구를 사용자 PC에서 실행한 뒤에만 산출된다. 새로운 학습·추론·CI·p-value를 수행하지 않았다.
