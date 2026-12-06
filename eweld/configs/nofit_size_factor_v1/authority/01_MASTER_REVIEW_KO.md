# JEET R1 — EWELD K5 Master 수용과 추가 분석 방향

기준일: 2026-12-06, Asia/Seoul  
원고: EETE-D-26-03518  
판정: **K5 완료 결과 수용. K3 주 결과 보존. 추가 GPU 학습은 현재 필수가 아니며, 한 가지 보충으로 군집 크기 수축 항의 무학습 절제를 권고.**

## 1. 결정

현재 K5는 추가 Resume 없이 완료된 결과로 수용한다. 같은 153개 TEST 고객·3seed에서 K3와 비교한 사후 분할·군집 수 민감도로 활용한다. 원고의 EWELD 주 결과는 K3로 유지하고 K5를 보충 결과로 연결한다.

추가 작업의 우선순위는 다음과 같다.

| 구분 | 판단 | 이유 |
|---|---|---|
| K5 재학습 또는 Resume | 불필요 | 360개 새 local fit, Global24 재사용, 보정80셀, 평가64행이 완료됨 |
| 월별 위험 분석 | 이번 Master에서 기존 결과 회수·재집계 완료 | 새 학습 없이 연간 severe=0의 범위를 보완함 |
| **군집 크기 수축 항만 제거하는 무학습 절제** | **한 가지 추가한다면 우선 권고** | R4.4와 구성요소 분리 비판에 직접 답하며 K3/K5 혼재 결과를 설명할 근거를 보강함 |
| max_steps 상향 | 현재 보류 | MONITOR상 예산 민감도 여지는 있지만 현재 완료 결과를 무효화하지 않음. 기존 standalone B5 보류 유지 |
| seed 추가 | 현재 보류 | K3/K5 동시 비교의 3→5seed 확대에는 추가 Global/local 학습과 보정이 필요함 |
| 다른 군집법 전체 실행 | 현재 보류 | 원 KEPCO의 세 군집법 근거와 외부 K3/K5가 이미 존재. 이번 리비전의 우선 빈틈은 구성요소 해석임 |

권고하는 후속은 고정된 예측에서 **size factor를 1로 바꾸는 한 가지 사후 절제**다. n0 후보 여러 개를 탐색하거나 TEST 결과가 좋은 설정을 새 주방법으로 선택하지 않는다. 기존 K3/K5 수용은 이 후속 분석의 완료를 조건으로 하지 않는다.

## 2. 입력과 직접 검토 범위

### 수신 자료

| 파일 | bytes | SHA-256 |
|---|---:|---|
| JEET_R1_EWELD_SPECTRAL_K5_MASTER_REVIEW_20261206_V1(1).zip | 7,185,653 | 35faf682eaefa73fb0128e5a153d0258edf69256c058c2d91ada0ff47fe50f2d |
| 별도 종합 MD | 26,649 | 797dda83fd23a39b0a648d682cf71bc6ce0a5da29058841b0d51a8596543e927 |

별도 MD와 ZIP 내부 보고서는 동일하다. 수신 ZIP 65항목의 CRC와 manifest 64payload를 검증했다. 원 결과를 추가로 찾아 다음 두 ZIP의 실제 bytes를 읽었다.

- 최종 K5: `JEET_R1_EWELD_SPECTRAL_K5_RESULT_20261206T044629047153Z_4f7e8dd4ed.zip`, 108,356,423 bytes, SHA `a0472d4c1c65e2dec4cb512a49ff71749b1ae313a1c4ae8f80cce5e6964f92d5`.
- 수용된 K3: `JEET_R1_EWELD_K3_8MODEL_RESULT_20261205T115643895227Z_2e4dd70f29(1).zip`, 74,487,768 bytes, SHA `94bc9e05eec711ecba5ba460e2d9ab22f70df5fce40b463b3787e1a3594ab9fe`.

직접 수행한 검토:

- 입력·복원 원본의 identity 및 선택한 원본 파일과 handoff 복사본의 연결 검사 2,178건 PASS.
- 고객×seed 29,376행 → 고객 9,792행 → 전체64/seed192/cluster320행, K3–K5 비교 및 bin 기여 등 수치 검사 133묶음 PASS.
- 원 K3 production의 고객·요약 값을 K5 비교표의 K3 열과 직접 대조.
- 양쪽 원 ZIP에서 각 분할의 월별 고객 평균108,864행/월요약768행을 회수하고 1,554개 검사로 월별 집계 및 같은 대상·시간 digest를 확인.
- K3 48개와 K5 80개 계수에서 원 Hierarchical 산식을 재구성하고 size=1일 때의 **계수 변화만** 산술적으로 계산.

원 K5의 21,015개 payload 전체 개별 해시 검사는 전담의 기존 검증 범위다. Master는 원 ZIP 전체 hash와 필요한 실제 member를 확인했고 그 전체 검사를 반복하지 않았다. 이전 PARTIAL→COMPLETE의 정상 작업 보존은 전담 복구 비교 기록을 수용했다. ZIP에 없는 full prediction NPZ/checkpoint를 다시 읽거나 GPU 계산을 수행하지 않았다. 새 CI·p-value는 생성하지 않았다. [E1–E4]

## 3. 완료 범위와 비교 조건

| 항목 | 확인된 상태 |
|---|---|
| K5 execution fingerprint | 0afc08a3ce69144de16694357dc78f89e4d88151c7a84fa4bd129beea39e00bb |
| K3 fingerprint | 826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94 |
| 신규 local fit | 360/360 COMPLETE |
| 기존 Global 재사용 | 24/24 IMPORTED_VERIFIED |
| logical state | 384/384; 384개 새 학습이라고 부르지 않음 |
| 구조적 Global fallback | 0 |
| DEV 보정 | 80/80셀, 각3seed |
| 최종 평가 | 전체64행, seed192행, cluster320행 COMPLETE |
| TRAIN/TEST 대상 | 156/153 |
| K5 TRAIN 군집 크기 | 41 / 41 / 36 / 18 / 20 |
| K5 TEST 군집 크기 | 40 / 41 / 35 / 17 / 20 |
| 입력/예측 | 504시간 →24시간, origin stride24시간 |
| 기간 | TRAIN2018–2019, MONITOR2020상반기, DEV2020하반기, TEST2021 |
| 단위·가중 | MAE/RMSE kWh; 고객별3seed 지표 평균 후 고객 동일 가중 |

TRAIN18명인 c3도 실제 학습을 완료했다. 기존 최소20은 경고 기준이므로 실행 계약에 어긋나지 않는다. 다만 모든 군집이20명 이상이었다고 쓰지 않는다.

K3/K5는 같은 Global을 재사용하므로 Global의 점수 차이는0이다. 동일153고객·TEST key/target의 PC 감사 기록 및 고객·월별 digest 연결을 확인했다. Global 재사용을 독립적 재학습 반복으로 세지 않는다. [E1–E3]

## 4. 성능이 보여 주는 내용

### K3→K5의 평균 MAE 방향

| 방법 | K5에서 MAE 감소 | K5에서 MAE 증가 |
|---|---:|---:|
| Scratch | 7모델 | 1모델 |
| Raw FullFT | 8 | 0 |
| Fixed FullFT | 8 | 0 |
| Raw L2-SP | 8 | 0 |
| Fixed L2-SP | 8 | 0 |
| Hierarchical FullFT | 3 | 5 |
| Hierarchical L2-SP | 2 | 6 |

Raw/Fixed의 개선이 Hierarchical까지 그대로 이어지지 않는다. 이것은 중요한 관찰이며, 유리한 방법만 추려 K5의 일반적 우월성을 주장하지 않는다.

### Hierarchical L2-SP의 K3/K5 비교

| 모델 | K3 MAE | K5 MAE | ΔMAE K5−K3 | K3 악화율 | K5 악화율 |
|---|---:|---:|---:|---:|---:|
| DLinear | 58.6554 | 58.8470 | +0.1915 | 0% | 0% |
| NLinear | 55.4357 | 55.4031 | −0.0326 | 0% | 0% |
| TiDE | 53.0963 | 53.1205 | +0.0242 | 2.614% | 3.268% |
| TSMixer | 54.9963 | 54.9823 | −0.0139 | 0% | 3.922% |
| iTransformer | 57.2214 | 57.2888 | +0.0674 | 3.922% | 2.614% |
| PatchTST | 63.1659 | 63.3239 | +0.1580 | 0% | 0% |
| N-BEATS | 63.9472 | 64.8243 | +0.8772 | 0% | 0% |
| N-HiTS | 61.6102 | 62.0404 | +0.4302 | 1.307% | 2.614% |

MAE 단위는 kWh이며 Δ는 반올림 전 원값으로 계산했다. 악화율은 각 모델의 Global보다 고객별 MAE가 커진 비율이다.

K5의 FT/L2 16계열에서 Hierarchical MAE는 모두 Global보다 낮고 Fixed보다 높다. Fixed→Hierarchical의 악화 고객 수는14계열에서 감소하고 DLinear 두 계열은0→0이다. 이 결과는 평균 정확도와 위험 완화의 절충을 지지한다.

L2-SP가 FullFT보다 낮은 MAE를 보인 모델 수는 Raw5/8, Fixed4/8, Hierarchical2/8이다. 따라서 원고는 L2-SP의 보편적 추가 우위와 수축의 위험 감소를 구분해야 한다.

Fixed FT/L2의16출력은 naive24보다 MAE가 낮지만, 신경망64출력 모두 naive24보다 sMAPE가 높다. 현재 K5 자체의 ZERO bin을 재합산하면 Fixed16출력의 sMAPE 격차 중88.5250–96.4815%가 ZERO 구간의 기여 차이로 설명된다. 이 진단으로 원 점수를 교체하거나0을 제외하지 않는다. [E2]

## 5. TSMixer와 잔여 위험

### EWELD와 VEA의 TSMixer를 구분한다

EWELD K5의 TSMixer는 local 학습을 모두 수행했다. Hierarchical에서112명의 예측이 Global과 같은 것은 **DEV 계수 λ=0의 결과**다. VEA S300의 구조적 학습 fallback과 다르다.

K5 L2-SP에서 λ>0인 c1의41명은35명 개선·6명 악화다. 전체 악화율6/153=3.922%와 활성 군집 악화율6/41=14.634%를 구분한다. Raw L2의90.850% 악화율이 수축으로 크게 낮아졌지만, Global 대비 평균 MAE 감소율은0.0254%로 작다. [E2]

### 연간 severe=0의 범위

연간 고객별3seed 평균에서 L2-SP Hierarchical의 severe(gain≤−5%)는8모델 모두0이다. 이는 다음 결과와 함께 보고해야 한다.

- FullFT Hierarchical에는 NLinear U117/U121과 iTransformer U22의3개 고객 사례가 남는다.
- NLinear 두 사례의 상대 악화는약−11.27%이지만 Global MAE는약0.0002776kWh, 방법 MAE는약0.0003089kWh다. 작은 분모의 영향이 있으므로 절대차도 같이 제시한다.
- L2-SP도 개별seed에서는 iTransformer seed42/123에 각각3개의 severe 사례가 남는다.

### 이번 Master에서 추가한 월별 분석

전담 handoff에서 빠졌던 월별 파일은 원 결과 ZIP에 이미 존재했다. 이를 직접 회수하여 재학습 없이 다음을 확인했다.

| 분할 | Hierarchical 경로 | 심한 악화의 모델·고객·월 조합 수 | 해당 고유 고객 수 |
|---|---|---:|---:|
| K3 | FullFT | 77 | 22 |
| K5 | FullFT | 72 | 12 |
| K3 | L2-SP | 78 | 24 |
| K5 | L2-SP | **19** | **9** |

K5 L2-SP의19조합은 iTransformer16, N-HiTS2, TSMixer1이다. 예를 들어 N-HiTS U228의5월 gain은약−10.61%이고 MAE가17.855→19.750kWh로 증가했다. TSMixer U49의3월 gain 약−5.76%는 MAE0.016507→0.017457kWh의 작은 절대 변화다.

조합 수에는 같은 고객의 모델·월 반복이 들어가므로19개의 독립 고객이나 통계적 유의성을 뜻하지 않는다. 월별 위험률의 분모도1–12월153/153/152/151/149/145/141/137/135/133/126/126으로 다르다. 전체기간 또는 모든 월에153을 일률적으로 적용하지 않는다.

이번 검토는 고객별3seed 평균의 월별 분석이다. 원 compact에서 제외된104MB `CUSTOMER_MONTH_SEED.csv`를 회수해 모든 개별seed×월을 새로 분석한 것은 아니다. 현재 연간·개별seed·월평균 근거로 잔여 위험을 설명할 수 있으며, 그 큰 파일의 재수집을 다음 작업의 선행조건으로 두지 않는다. [E3]

## 6. 왜 size factor의 무학습 절제를 권고하는가

현재 Hierarchical 계수는 fixed 계수에 seed 일관성·군집 크기·안정성 항을 곱하고0.05 단위로 반올림한다. 군집 크기 항은 n/(n+75)다.

| 분할 | 군집별 크기 수축 항 |
|---|---|
| K3 | 0.4681 / 0.3902 / 0.3590 |
| K5 | 0.3534 / 0.3534 / 0.3243 / 0.1935 / 0.2105 |

K5의 작은 군집은 같은 local 예측이 있더라도 Global 쪽으로 더 수축시키는 조건을 만든다. 다만 K3/K5의 membership·모델 채널·학습 결과·DEV 계수도 달라지므로 이 항 하나가 K3→K5 차이의 단독 원인이라고 현재 결과만으로 입증할 수는 없다.

후속의 비교 질문은 다음 하나로 고정한다.

> 각 분할의 학습된 Global/local 예측과 DEV 근거를 그대로 둔 상태에서, 군집 크기 항만1로 바꾸면 정확도·위험은 어떻게 달라지는가?

범위는 **K3/K5 × 8모델 × FullFT/L2-SP =32계열**, 계수는 **48+80=128셀**이다. 기존3seed와 동일 TEST keys/targets를 유지한다. 학습·forward 예측을 추가하지 않고 PC의 저장된 pointwise 예측을 혼합하여 점수를 계산한다.

보존할 항목은 fixed λ, DEV gain, f_seed, stability,0.10 안정화 항,0.05 반올림과 Python ties-to-even 규칙이다. size factor만1로 둔다. n0 후보 탐색, 새 fixed λ 선택, clipping, epsilon 추가,0고객 제외는 범위에 없다.

### 현재 확인한 것은 계수 산술뿐이다

| 구분 | 원 계수 cell | size=1에서 바뀌는 cell | 원 λH 범위 | 예상 size=1 λ 범위 |
|---|---:|---:|---:|---:|
| K3 | 48 | 44 | 0–0.35 | 0–0.85 |
| K5 | 80 | 78 | 0–0.30 | 0–0.90 |

원식을128셀에서 재구성해 저장 λH와 일치함을 확인했다. 위 size=1 계수는 기존 metadata에서 계산한 값이며 **새 예측 혼합·MAE·위험 결과는 아직 없다.** λ가 커진다고 TEST MAE가 반드시 좋아지는 것도 아니다.

이 후속은 R4.4와 R3.3의 수축 항 영향, R4.3/Reviewer4 말미의 구성요소 분리 문제에 직접 보탬이 된다. n0=75가 최적이라는 증명이나 K5 전체 효과의 단독 원인 증명으로 확대하지 않는다. 기존 B4의 DLinear 예비 size=1 진단과도 run·범위를 구분한다. [E4]

## 7. 다른 확대 실험의 우선순위

### max_steps

이번 K5 local360개 중 cap 도달196개, MONITOR 조기 종료164개다. best가 cap의 마지막10%에 있는 경우151개, cap 자체인 경우44개다. 이44개는 기록상 마지막 최대5개 validation check도 감소 방향이어서 예산 민감도 여지는 있다.

하지만 cap 도달만으로 미수렴이나 현재 결과의 무효를 판정할 수 없다. 과거 문의와 달리8모델 전체를2000step으로 실행한 것도 아니다. 모델별 local cap은2000/2000/3000/3000/3000/4500/4000/4000이다.

추후 예산 민감도를 별도 결정한다면 MONITOR 근거와 낮은 비용상 DLinear가 설명 가능한 후보다. TSMixer는 Scratch15/15가cap이지만 FT/L2 합계는3/30만cap이므로 나쁜Raw TEST 성능만을 이유로 전이cap을 늘리는 우선순위는 낮다. 이번에는 standalone B5 보류를 유지한다.

### seed·다른 군집법

K5에 새seed2개를 추가하면 같은 범위에서 새Global16+local240=256fit이다. K3/K5를 같은5seed로 맞추려면 공유Global16+K3local144+K5local240=400fit이 필요하다. 다른 군집법 K5·8모델·3seed도 Global24를 검증해 재사용하더라도 새local360fit이다. 이는 가능한 추가 범위이지 이번에 실행을 지시한 작업 수가 아니다.

현재 VEA S600과 원고 통합을 병행하는 상황에서는 단일 size=1 무학습 절제의 효용이 더 높다. 기존3seed, K3주결과/K5보조결과를 유지한다. 추가 학습으로 유리한결과를 반복 탐색하지 않는다. [E4]

## 8. 후속 전담 산출물과 일정

B 전담의 다음 산출물은 **K3/K5 size factor=1 무학습 절제 도구 ZIP 한 개**다. 기존 PC 결과를 읽기 전용으로 사용하고 새 별도 결과 폴더에 계수·재혼합 평가·비교표·실행 기록을 저장한다. 기존 parser·평가 함수와 실제 저장 형식을 확인해 최소한의 별도 도구로 구현한다.

Master 패키지에는 실제 source snapshot, 양쪽 계약/계수·핵심표, 기대 계수128행 및 월별 보완 근거를 직접 포함한다. 후속 전담에서 Library 접근을 선행조건으로 하지 않는다. 실제 pointwise 예측 배열은 사용자 PC에 있으며 요약 CSV만으로 새 혼합 MAE를 정확히 계산할 수 없다.

12월9일 주요 계산 마무리,10일 통합,11일1차 제출과14일 예비 제출을 유지한다. 이번 추가 분석은 GPU 학습을 요구하지 않지만 실제 I/O·점수 계산 시간은 PC에서 측정한다. 완료시간을 임의로 몇 분으로 보장하지 않는다.

## 9. 리뷰 현황 반영

| 이슈 | 이번 업데이트 |
|---|---|
| R4.1 | EWELD K5의새local360+Global24재사용과8방법비교 수용. 내부A4를 대체하지 않음 |
| R4.3 | Raw/Fixed/Hierarchical 및FT/L2 혼재순위 확인. size단일절제 추가권고 |
| R4.4 | K3/K5 실제128계수와크기항 변화 확인. 무학습성능절제는계획상태 |
| R4.5 | 이미수용된EWELDK3·VEAS300에EWELDK5사후민감도 추가. 추가학습을완료조건으로요구하지않음 |
| R4.6 | 동일153고객에서K3/K5분할민감도와TSMixer의λ0/활성범위 수용. 세군집법예측검증으로표현하지않음 |
| R4.7 | 연간L2severe0의한계,FT/seed/month잔여손해 및월별분모 보완 |
| R3.3 | n/(n+75)의관측된역할과단일절제계획 연결. 정확한상수의최적성은미입증 |

R4.2 통계 및 R4.9 C4의 별도 검토 상태를 이번 결과로 완료 처리하지 않는다. VEA S600도 기존 계획을 유지하며 실제 완료로 바꾸지 않는다. 원고·답변서 파일과 제출 작업은 이번 검토에서 수행하지 않았다.

## 10. 근거

- E1: `evidence/K5_INTEGRITY_MASTER_REVIEW.md/.json`, 원/수신manifest·상태·dependency/support 기록.
- E2: `evidence/K5_NUMERIC_MASTER_REVIEW.md/.json`, 주요16계열·K3/K5방향·severe·zero 기여CSV 및수용K3원값대조.
- E3: `evidence/K3_K5_MONTHLY_MASTER_REVIEW.md/.json`, 월별support·summary·severe사례, `source_records/monthly/EXTRACTION_PROVENANCE.json`.
- E4: `evidence/K5_FOLLOWUP_SCOPE_REVIEW.md/.json`, 예산/0계수표, `K3_K5_SIZE_FACTOR_ONE_EXPECTED_COEFFICIENTS128.csv`와계수산술precheck.
- 리뷰 원문: 2026-12-03 major revision letter의 Reviewer3 항목3, Reviewer4 Reliability·구성요소·외부검증 관련 문단을 재확인했다. 리뷰어가 size=1을 직접 지정한 것은 아니며 본 검토의 대응 제안이다.

첨부 전달 ZIP은 검토와 다음 작업을 위한 자료이며 full runtime/checkpoint/prediction 백업이 아니다. PC의 완료K3/K5를 보존한다.
