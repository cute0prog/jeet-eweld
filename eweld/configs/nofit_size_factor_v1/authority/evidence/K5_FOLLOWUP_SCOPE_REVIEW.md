# EWELD K5 추가 실험 범위 검토

검토일: 2026-12-06, Asia/Seoul

## 1. 판단

**현재 K5를 완결하거나 수용하기 위한 추가 신경망 학습은 필요하지 않다.** 기존 K3를 주 결과로, 완료된 K5를 분할·군집 수 민감도로 유지할 수 있다.

추가 작업을 한 가지 더 한다면 **K3와 K5 양쪽의 모든 8모델·FT/L2 경로에 대해 size factor만 1로 둔 무학습 절제**를 권고할 가치가 높다. 이 작업은 필수 제출 조건은 아니지만, R4.4의 고정 상수·군집 조건별 효과와 구성요소 분리 비판에 직접 연결된다. 기존 B4의 size=1 진단은 DLinear 예비 범위이므로 이번 전체 모델 비교가 추가 정보를 제공한다.

다른 군집 알고리즘, 새 seed 2개, 전 모델 max_steps 확대보다 이 단일 절제의 질문과 비용이 명확하다. 새 n0 값을 찾아 제안 방법의 점수를 개선하는 작업으로 확장하지 않는다.

## 2. 직접 검토한 범위

현재 K5의 frozen EXECUTION_CONTRACT, COEFFICIENTS 80행, TRAINING_COST 384행, VALIDATION_CURVE_DIAGNOSTIC 384행, BUDGET_DIAGNOSTIC을 읽었다. local 360행의 cap·checkpoint·curve 방향과 비용을 재집계했다. 기존 λH 식을 80개 cell에서 재구성해 저장값과 1e-12 이내로 일치함을 확인했다.

또한 size=1의 계수 값만 산술적으로 계산했다. 예측을 혼합하거나 새 성능을 평가하지 않았다. 새 fit·신경망 forward·CI·p-value는 없다. 현재 전달본에 실제 runtime Python 소스 및 K3 계수 원본이 없으므로, 후속 실행은 사용자 PC의 기존 frozen 계약·계수·예측을 확인해 그대로 사용해야 한다.

## 3. K5 Raw/Fixed 개선과 Hierarchical 다수 악화의 해석

현재 K3–K5 비교에서 raw/fixed FT 및 L2-SP는 각각 8모델 모두 K5의 평균 MAE가 낮지만, hierarchical L2-SP는 2모델 개선·6모델 악화다. 군집 배정과 local 예측뿐 아니라 계층 수축의 크기 항도 함께 달라지므로 이 결과들은 양립할 수 있다.

| 분할 | TRAIN 군집 크기 | n/(n+75) |
|---|---|---|
| K3 | 66 / 48 / 42 | 0.4681 / 0.3902 / 0.3590 |
| K5 | 41 / 41 / 36 / 18 / 20 | 0.3534 / 0.3534 / 0.3243 / 0.1935 / 0.2105 |

K5의 80개 계수 중 λH=0은 8개다. Fixed 선택 자체가 0인 2개와 감쇠·반올림으로 0이 된 6개를 구분한다. 동일 fixed λ·f_seed·stability·반올림을 유지하고 size만 1로 놓는 계수 산술에서는 78개 계수가 커지고 2개는 0을 유지하며, 범위는 0–0.9가 된다. **이는 점수 개선을 측정한 결과가 아니다.**

작은 군집에서 Global 쪽으로 더 강하게 수축되는 메커니즘은 실제 계수로 설명할 수 있다. 그러나 현재 표만으로 K3→K5 성능 차이 전체의 원인이 size 항 하나라고 입증되지는 않는다. Cluster membership, 채널 구성, raw 예측, fixed λ와 seed 안정성도 함께 변했다. 큰 λ가 언제나 더 낮은 MAE를 준다고 가정하지 않는다.

## 4. 권고하는 단일 무학습 절제의 범위

### 비교 범위

- K3와 K5 두 분할.
- 8개 모델의 FullFT와 L2-SP 두 경로: 총 32개 계열.
- 기존 seed 42/123/777과 동일한 153개 TEST 고객·원점·horizon·target.
- 계수는 K3 48개 + K5 80개 = 128개 cell.
- 유일하게 바꾸는 항은 f_size=1이다.
- 기존 fixed λ, f_seed, stability, 반올림 방식과 간격은 그대로 둔다. DEV gain이나 fixed λ를 다시 선택하지 않는다.

원 Global/raw 예측이 정렬된 캐시를 읽어 새 혼합값을 계산하므로 **새 신경망 학습과 forward 추론은 필요하지 않다.** 다만 파일 읽기·재혼합·metric 계산 비용은 발생한다. 두 방법의 요약 MAE만으로 혼합 MAE를 복원할 수 없으므로 PC의 실제 pointwise 예측 또는 동등한 충분자료가 필요하다.

### 반환할 결과

각 32계열에서 기존 Hierarchical과 size=1의 MAE·RMSE·sMAPE, 고객별 상대 gain, negative/severe 고객 수를 같은 정의로 비교한다. Raw·Fixed·Global은 기존 기준으로 함께 제시한다. Seed별·월별 예외를 보존한다. K3/K5의 동일 고객 비교에서 절대 MAE 차이와 상대 gain의 평균을 혼용하지 않는다.

128개 계수 표에는 original/size1 λ, n, 원 size factor, f_seed, stability, rounding 및 0이 되는 이유를 남긴다. 기존 공식 출력은 수정하지 않고 별도 사후 절제로 기록한다. 원 2021 TEST를 이미 관찰한 후의 분석이며 새 독립 holdout 검증이 아니다.

이 실험이 보여줄 수 있는 것은 **각 분할의 고정 예측 조건에서 size 항을 제거했을 때의 정확도·위험 변화**다. Size=1에서 평균 정확도가 회복돼도 개별 위험이 커질 수 있고, 결과가 반대일 수도 있다. 결과 방향을 미리 정하지 않는다. 이 비교를 K3→K5 전체 변화의 순수한 인과 분해로 표현하지 않는다.

### 이번 범위에서 제외할 것

n0 grid 탐색, TEST에서 좋은 모델만 선택, fixed λ 재선택, 안정성 항까지 동시 제거, 예측 클리핑, 0 관측·고객 제외, continuous λ 또는 더 작은 반올림 간격의 성능 탐색은 추가하지 않는다. 별도 CI·p-value도 이번 단일 절제의 필수 산출물로 넣지 않는다.

월별 상세 파일은 compact에서 생략됐지만 root가 원 ZIP에서 회수·검토 중이다. 이미 확보되는 월별 근거를 다시 요청하는 별도 업무를 만들 필요는 없다.

## 5. max_steps 확대의 필요성

Local 360건 중 cap 도달은 196건, best가 cap의 마지막 10%에 있는 경우는 151건, best가 cap 자체인 경우는 44건이다. 44건은 마지막 최대 5회의 MONITOR loss 방향도 감소였다. 이는 예산 민감도를 추후 검토할 근거지만 미수렴 판정이나 전 모델 cap 확대 필요를 뜻하지는 않는다. 반대로 best checkpoint 복원만으로 충분한 수렴을 보증해서도 안 된다.

| 모델 | local 수 | cap 도달 | best 마지막 10% | best=cap |
|---|---:|---:|---:|---:|
| dlinear | 45 | 40 | 28 | 8 |
| itransformer | 45 | 26 | 24 | 7 |
| nbeats | 45 | 29 | 26 | 7 |
| nhits | 45 | 28 | 26 | 8 |
| nlinear | 45 | 30 | 10 | 3 |
| patchtst | 45 | 14 | 9 | 0 |
| tide | 45 | 11 | 10 | 3 |
| tsmixer | 45 | 18 | 18 | 8 |

DLinear는 40/45가 cap에 도달하고 8개가 best=cap이며 기록된 fit 합은 약 0.42시간이다. 이후 한 모델 예산 민감도를 한다면 MONITOR 기록과 비용을 근거로 설명할 수 있는 후보다. 방법별 공정성을 위해 해당 모델의 5군집×3seed×Scratch/FullFT/L2-SP=45 local을 같은 더 큰 cap으로 비교해야 한다. 원 Global과 다른 설정을 유지하고 새 DEV 계수는 별도로 계산해야 한다.

TSMixer는 Scratch 15/15가 cap이지만 FT/L2 전이 경로는 합계 3/30만 cap이다. 따라서 Raw TEST 성능이 나쁘다는 이유로 전이 경로 cap만 늘리는 우선순위는 낮다. PatchTST는 best=cap이 0개여서 현재 근거로 일괄 확대할 필요도 낮다.

**standalone B5는 보류를 유지한다.** 위 후보는 현재 실행 지시가 아니며 K5 수용의 선행조건도 아니다. VEA S600과 12월 11일 제출 목표를 고려하면 신경망 예산 탐색보다 위 단일 무학습 절제와 문서 통합을 우선하는 것이 적절하다.

## 6. seed·군집법 확대의 가치와 비용

현재 같은 3seed를 보존하면 K3/K5의 비교와 seed별 변동을 제시할 수 있다. K5에 새 seed 2개를 추가하려면 유효 재사용 상태가 없는 조건에서 Global 16개와 local 240개, 합계 256개의 학습이 필요하다. K3도 같은 2seed를 추가하면 공유 Global 16개 + K3 local 144개 + K5 local 240개 = 총 400개의 신규 학습이 된다. 새 5seed DEV 계수를 별도로 산출하고 기존 3seed 결과도 보존해야 한다.

Seed 추가는 독립 고객 수를 늘리거나 공통 시간 충격의 의존성을 해결하지 않는다. 다른 군집 알고리즘 K5로 8모델·3seed를 실행하면 Global 24개를 검증 후 재사용하는 조건에서 새 local 360개가 필요하다. 현재 Spectral K3/K5를 다른 두 알고리즘의 예측 강건성까지 검증했다고 쓰지 않는 한, 이번 리비전에서 이 범위까지 반드시 확대할 이유는 낮다.

## 7. 우선순위

| 구분 | 작업 | 신규 신경망 학습 |
|---|---|---:|
| 필수 서술 | K3 주 결과·K5 민감도, 360 신규+24 재사용, fallback 0과 λ0의 구분, 동일 지원, 혼재 순위·seed/month 위험 | 0 |
| 권고 보충 | K3/K5 모두에서 8모델·FT/L2 전 계열의 size=1 단일 절제 | 0 |
| 기존 근거 정리 | 회수된 월별·군집별 위험과 128개 계수·기존 결과 연결 | 0 |
| 보류 | 새 seed, 다른 군집법 전 실행, cap/alpha/n0 탐색, 모델 구조 변경 | 큰 추가 범위 |

## 근거

- source_evidence/EXECUTION_CONTRACT.json
- source_evidence/calibration/COEFFICIENTS.csv
- source_evidence/TRAINING_COST.csv
- source_evidence/VALIDATION_CURVE_DIAGNOSTIC.csv
- source_evidence/BUDGET_DIAGNOSTIC.json
- 01_COMPLETION_REVIEW_KO.md
- appendices/SCIENTIFIC_SCOPE_REVIEW_KO.md

동반 K5_LOCAL_MONITOR_BUDGET_SUMMARY.csv와 K5_ZERO_LAMBDA_MECHANISM.csv는 위 기존 표의 재집계다. 이 검토 자체에서 원 NPZ·checkpoint를 재개방하거나 새로운 성능 실험을 수행하지 않았다. K3의 예산·계수 개수는 승인된 기존 K3 범위(3군집·8모델·2전이·3seed)의 명세에 따른 것이며 이번 K5 파일의 실측 행으로 가장하지 않는다.
