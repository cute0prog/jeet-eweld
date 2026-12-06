# EWELD Spectral K5 실행 완료 검토 및 Master 전달

검토일: **2026-12-06, Asia/Seoul**  
대상: `main_v1_0afc08a3ce69144de1669435`의 최종 compact result  
검토 성격: 첨부 결과의 무결성, 복구 이력, 집계 산술 및 과학적 해석을 검토했다. 새 학습·예측·보정이나 CI·p-value 생성은 수행하지 않았다.

## 1. 결론과 현재 상태

**K5 전체 실행 완료를 확인했다. 이번 실행을 완결하기 위한 추가 Resume는 필요하지 않다.** 최종 실행 기록은 COMPLETE이며, 신규 local 학습 360건과 기존 K3 Global 24건 재사용, DEV 보정 80개 cell, TEST의 64개 주 결과가 모두 갖추어졌다. 이 완료 판단과 논문에서 사용할 주장의 수용 여부는 구분한다. 기존 Master 계약대로 K3를 주 결과로 유지하고 K5를 사후 분할·클러스터 수 민감도 결과로 전달한다. [S1–S4]

성능의 핵심은 **평균 예측오차와 고객별 악화 위험의 절충**이다. Hierarchical L2-SP는 8개 모델 모두에서 Global보다 평균 MAE가 낮지만, fixed L2-SP보다는 8개 모두 높다. K3에서 K5로 바뀌면서 raw/fixed FT와 L2-SP는 각각 8개 모두 MAE가 낮아졌지만 hierarchical L2-SP는 2개 모델만 낮아졌다. 따라서 K5가 주방법을 일관되게 개선했다는 결론은 지지되지 않는다. [S5–S7]

| 완료 항목 | 결과 |
|---|---:|
| 실행 상태 | COMPLETE, 사용자 콘솔 exit=0 |
| K3 Global 재사용 | 24/24 IMPORTED_VERIFIED |
| 신규 local 학습 | 360/360 COMPLETE |
| 전체 logical state | 384/384 |
| Selection / TEST prediction bank | 각각 384/384 |
| DEV 보정 cell | 80/80 COMPLETE, 모두 3개 seed |
| 전체 / seed / cluster 평가 행 | 64/64, 192/192, 320/320 COMPLETE |
| 실행 audit | 19/19 PASS |
| 이번 최종 재실행의 실패 목록 | 빈 목록 |
| 모델 실패를 Global로 대체한 structural fallback | 0 |

`completed_neural_fits=384`라는 일부 필드에는 재사용 Global이 포함된다. 대외 서술은 **신규 local 학습 360건 + 과거 Global 재사용 24건 = logical state 384개**로 통일한다. 보정된 fixed/hierarchical 산출은 별도의 추가 신경망 학습을 뜻하지 않는다. [S2,S3]

## 2. 원본 확인과 독립 검토의 범위

대상 원본은 다음 파일이다.

`JEET_R1_EWELD_SPECTRAL_K5_RESULT_20261206T044629047153Z_4f7e8dd4ed.zip`

- 압축 크기: **108,356,423 bytes**.
- SHA256: `a0472d4c1c65e2dec4cb512a49ff71749b1ae313a1c4ae8f80cce5e6964f92d5`.
- ZIP 항목: **21,016개** = 원본 export manifest 1개 + manifest가 열거한 파일 21,015개.
- 열거한 파일 **21,015개 전부**의 크기와 SHA256을 확인하고, 파일을 읽을 때 CRC도 검사했다. 내부 manifest와 실제 ZIP 구성이 일치했다.
- 첨부 SHA sidecar 및 receipt와 일치했다.
- 실행 audit 파일 SHA256도 receipt에 기록된 `9eaf85a6a3d0ea72f0237790fc3f9038707bc96d9010078204c5262eef0d921c`와 일치. [S1,S3]

추가로 원예측 배열 없이 가능한 **수치 집계의 독립 산술 대조**를 수행했다. 고객×seed 29,376행의 오차합·제곱오차합·sMAPE합으로 각 지표를 복원하고, 고객 9,792행의 3-seed 평균과 Global gain, 전체 64행, seed별 192행, cluster별 320행 및 K3–K5 paired 64행을 다시 합산했다. Neural 64개 조합과 seasonal 16개 조합의 target-bin 기여 합도 공식 점수에 맞았다. 13개 검사가 모두 PASS였으며, 최대 절대 산술 차이는 **2.274×10⁻¹³**이었다. 이는 수치 저장 및 평균 계산의 반올림 수준이다. [S8]

이 검토가 보증하는 범위는 **제공된 기록·수치표의 완결성, 동일성, 내부 산술 일관성**이다. 원본 NPZ prediction array나 full checkpoint를 다시 열어 전체 평가값을 재계산한 독립 재현 실험은 아니다. 실행 audit도 스스로 이 범위를 명시한다. [S3,S8]

Compact export에서 빠진 주요 항목은 full prediction arrays, full checkpoints, raw/hourly cache와 104,582,336-byte `evaluation/CUSTOMER_MONTH_SEED.csv`이다. 해당 파일은 compact text 크기 제한 때문에 제외되었으며, 완료 실패와 같은 의미가 아니다. 본 handoff도 full resume bundle을 대신하지 않는다. [S1]

## 3. PARTIAL에서 COMPLETE로의 복구

이전 02:46 UTC 결과와 최종 04:47 UTC 결과는 같은 실행 fingerprint를 유지했다.

`0afc08a3ce69144de16694357dc78f89e4d88151c7a84fa4bd129beea39e00bb`

| 항목 | 이전 PARTIAL | 최종 COMPLETE | 복구 결과 |
|---|---:|---:|---|
| local 학습 완료 | 356 | 360 | 미완료 4개만 다시 학습 |
| Global 재사용 | 24 | 24 | 기존 식별 기록 보존 |
| selection bank | 377 | 384 | 7개 추가 |
| test bank | 144 | 384 | 240개 추가 |
| 주 결과 COMPLETE | 24/64 | 64/64 | 전체 평가 완결 |

기존 정상 380개 상태의 `training_summary.json`, `FORECAST_JOB.json`, `best_state_identity.json`은 이전·최종 ZIP 간 모두 바이트 동일했다. 기존 selection bank 377개와 test bank 144개의 `PREDICTION_BANK.json`도 변경·누락 없이 보존되었다. 비교한 source/config와 `EXECUTION_CONTRACT.json`, `SOURCE_MANIFEST.json`, `MASTER_DECISION.json`의 내용도 동일했다. 이것은 포함된 **기록 파일**의 동일성 확인이며, ZIP에 없는 checkpoint/array 바이너리를 직접 다시 해시한 것은 아니다. [S9]

실패 학습 4건의 최종 best/end step은 DLinear seed42 L2-SP c2=1800/2000, PatchTST seed42 L2-SP c3=4400/4500, NLinear seed777 L2-SP c3=1300/2000, iTransformer seed777 Full FT c3=3000/3000이었다. 이 4건은 committed full checkpoint가 없어 같은 설정으로 step 0에서 재시작했다. 전체 실행의 Resume는 성공했지만, 이 네 학습 자체를 optimizer checkpoint 연속 재개라고 부르지 않는다. [S9]

별도 selection 실패 3건(TiDE seed777 Scratch c0, TiDE seed777 L2-SP c1, iTransformer seed777 L2-SP c0)은 기존 완료 학습을 보존하고 예측만 복구했다. 기존 native worker 비정상 종료의 근본 원인을 이번 성공만으로 GPU 경합 또는 특정 프로그램 탓으로 확정하지 않는다. [S9]

## 4. 데이터·설정과 지표를 읽는 방법

- 학습: 2018–2019. MONITOR: 2020년 상반기. DEV selection: 2020년 하반기. TEST: 2021년.
- 입력 history=504시간, horizon=24시간, 예측 origin stride=24시간.
- 모델: DLinear, NLinear, TiDE, TSMixer, iTransformer, PatchTST, NBEATS, NHITS.
- seed: 42, 123, 777. seed를 독립 고객으로 세지 않는다.
- 기존 cohort는 156개 업체이다. TEST에서 승인된 window가 있는 153개 업체를 평가한다. U123·U134·U245는 승인 TEST window가 0이며, 모델 실패나 불리한 결과를 이유로 추가로 업체를 제거하지 않았다.
- 저장된 Spectral K5 seed42 분할을 재사용했으며 재클러스터링하지 않았다.
- 공개 데이터의 값 존재 mask는 배포된 값의 존재를 뜻하며, 공급자가 가공하기 이전의 원시 관측 여부까지 보증하지 않는다. [S4,S10]

공식 집계 순서는 **고객×seed별 지표 → 고객별 세 seed 지표의 동일 가중 평균 → 고객 간 동일 가중 평균**이다. 예측을 먼저 앙상블한 점수가 아니다. MAE·RMSE 단위는 kWh, sMAPE 단위는 %이며, RMSE도 고객·seed별 RMSE를 평균한 값이다. 주 지표는 MAE이고 RMSE·sMAPE는 보조 지표이다. [S4,S5]

고객 i의 gain은 `100×(Global 고객 MAE−방법 고객 MAE)/Global 고객 MAE`이다. NTR은 gain<0인 고객 비율, severe NTR은 gain≤−5%인 고객 비율이다. 현재 153개 업체 모두에서 Global MAE가 양수라 상대 gain이 정의된다. 고객 gain 평균과 **전체 평균 MAE의 비율로 구한 감소율**은 서로 다른 지표이므로 혼용하지 않는다. [S5,S8]

## 5. K5 정확도와 고객별 위험

아래는 L2-SP 경로를 읽기 쉽게 추린 표다. Raw는 보정 전 로컬 예측, fixed는 DEV에서 선택한 고정 혼합계수, hierarchical은 표본수·seed 안정성에 따른 추가 수축을 적용한 예측이다. NTR은 각 모델의 Global 대비이며 3-seed 고객 평균 기준이다. 전체 8개 방법의 MAE·RMSE·sMAPE·NTR 표는 `appendices/METRICS_REVIEW_KO.md`에 수록했다. [S5,S7]

| 모델 | Global MAE | Raw L2 MAE | Fixed L2 MAE | Hier L2 MAE | Raw NTR % | Hier NTR % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DLinear | 61.6900 | 54.7789 | 54.7782 | 58.8470 | 0.000 | 0.000 |
| NLinear | 56.1199 | 54.5190 | 54.4335 | 55.4031 | 8.497 | 0.000 |
| TiDE | 53.5949 | 52.8133 | 52.5746 | 53.1205 | 17.647 | 3.268 |
| TSMixer | 54.9963 | 57.5034 | 54.9480 | 54.9823 | 90.850 | 3.922 |
| iTransformer | 58.9069 | 55.7229 | 55.4824 | 57.2888 | 11.765 | 2.614 |
| PatchTST | 66.2804 | 56.7289 | 56.6326 | 63.3239 | 2.614 | 0.000 |
| NBEATS | 69.9637 | 56.5397 | 56.4610 | 64.8243 | 5.882 | 0.000 |
| NHITS | 65.1314 | 56.4568 | 56.3575 | 62.0404 | 4.575 | 2.614 |

**Hier L2 대 Global:** 평균 MAE는 8개 모델 모두에서 감소했다. 평균 MAE 비율 감소 범위는 0.0254%–7.3459%이다. 따라서 모든 모델에 개선 방향이 있었다는 기술은 가능하지만 효과 크기는 모델마다 매우 다르다.

**Hier L2 대 fixed:** 8개 모델 모두에서 MAE가 더 높다. Raw L2와 비교해도 TSMixer를 제외한 7개 모델에서 MAE가 더 높다. 위험을 줄이기 위해 Global 쪽으로 더 수축하는 대신 평균 오차 개선 일부를 포기하는 양상이다. Fixed L2는 DLinear에서 NTR이 이미 0이므로 계층 보정이 추가 위험 감소 없이 MAE를 높이는 사례도 함께 보고해야 한다.

**L2-SP 대 Full FT:** Hier L2가 Hier FT보다 MAE가 낮은 모델은 DLinear와 TiDE 두 개뿐이다. 이 실험을 L2-SP 자체의 보편적인 우월성으로 해석하지 않는다. 이 표를 보고 TEST에서 가장 좋아 보이는 모델·방법을 새로 선택하는 절차도 이번 검토에 포함하지 않는다. [S5,S7]

**TSMixer의 작동 양상:** Raw L2의 NTR은 90.850%, severe NTR은 52.941%였다. Fixed L2에서 NTR=16.340%, Hier L2에서 3.922%로 줄었다. 그러나 Hier L2의 평균 MAE 감소율은 Global 대비 0.0254%이며, 153개 고객 중 112개 고객의 예측은 λ=0이므로 Global과 동일하다. 적응이 거의 모든 고객에서 성공한 결과로 설명해서는 안 된다. λ가 0보다 큰 c1의 41개 고객 중 35개 고객은 개선되었고 6개 고객은 악화되었다. [S5,S11]

**Primary severe NTR과 개별 seed는 구분한다:** Hier L2의 3-seed 고객 평균 기준 severe NTR은 8개 모델 모두 0이다. iTransformer seed 42·123에서는 각각 3/153=1.961%의 severe NTR이 남으며, 최악 gain은 −6.023%, −7.425%이다. “모든 seed·모든 고객에서 5% 이상 악화가 없다”는 표현은 틀리다. iTransformer의 aggregate worst gain도 −4.925%로 severe 경계에 가깝다. [S5,S6]

### 계절 naïve와의 비교도 유지

현재 seasonal naïve24의 MAE/RMSE/sMAPE는 **59.7273 / 108.2117 / 28.4894%**, naïve168은 **89.4862 / 152.6926 / 41.8197%**이다. 16개 baseline 행 모두에서 153개 고객의 원래 target support가 완전하다. Fixed FT/L2의 16개 조합은 모두 naïve24보다 MAE가 낮지만, Hier L2는 PatchTST·NBEATS·NHITS에서 naïve24보다 MAE가 높다. Neural 결과의 sMAPE는 모두 naïve24보다 높으며 이 차이도 숨기지 않는다. [S12]

## 6. K3–K5 동일 고객 비교

K3·K5 비교는 동일한 153개 고객의 실제 TEST key/target 일치를 검사하고 기존 평가 평균과 대조한 paired 기술 통계다. Global 24개는 같은 상태를 재사용하므로 8개 모델 모두에서 Global MAE/RMSE/sMAPE 차이가 0이며, 독립적인 재학습 반복으로 세지 않는다. [S7,S13]

| 모델 | K3 Hier L2 MAE | K5 Hier L2 MAE | ΔMAE K5−K3 | K3 NTR % | K5 NTR % |
| --- | ---: | ---: | ---: | ---: | ---: |
| DLinear | 58.6554 | 58.8470 | +0.1915 | 0.000 | 0.000 |
| NLinear | 55.4357 | 55.4031 | -0.0326 | 0.000 | 0.000 |
| TiDE | 53.0963 | 53.1205 | +0.0242 | 2.614 | 3.268 |
| TSMixer | 54.9963 | 54.9823 | -0.0139 | 0.000 | 3.922 |
| iTransformer | 57.2214 | 57.2888 | +0.0674 | 3.922 | 2.614 |
| PatchTST | 63.1659 | 63.3239 | +0.1580 | 0.000 | 0.000 |
| NBEATS | 63.9472 | 64.8243 | +0.8772 | 0.000 | 0.000 |
| NHITS | 61.6102 | 62.0404 | +0.4302 | 1.307 | 2.614 |

ΔMAE<0이 개선이다. Hier L2에서는 **NLinear·TSMixer만 개선, 나머지 6개 모델은 악화**했다. 가장 큰 증가량은 NBEATS +0.8772 kWh, 다음은 NHITS +0.4302 kWh였다. 모델별 효과를 한 개의 모델 평균으로 뭉쳐 일반적 개선으로 해석하지 않는다.

반면 raw FT·fixed FT·raw L2·fixed L2는 각 방법에서 8개 모델 모두 K5의 MAE가 낮다. Scratch는 7개 모델에서 개선되고 1개에서 악화되었으며, Hier FT는 3개에서 개선되고 5개에서 악화되었다. K5의 세분화가 보정 전 또는 고정 보정의 평균 오차에 유리한 패턴은 있지만, 계층 보정까지 동일하게 유리하지는 않았다. [S7]

NTR도 일관되게 낮아지지 않았다. Hier L2에서 iTransformer는 3.922→2.614%로 낮아졌지만 TiDE는 2.614→3.268%, TSMixer는 0→3.922%, NHITS는 1.307→2.614%로 높아졌다. 나머지 4개 모델은 0을 유지했다. [S7]

K3→K5에서 customer membership, 다변량 채널 구성, local fit 개수, 표본수 수축 항과 비용이 함께 바뀌므로 이 차이를 K만의 인과효과라고 부르지 않는다. iTransformer처럼 평균 MAE는 악화했지만 고객별 상대 gain 평균이 소폭 양수인 경우도 있다. 분모가 다른 두 통계의 부호가 달라질 수 있으며 공식 지표를 일관되게 구분한다. [S4,S7]

## 7. 최소 클러스터와 보정 계수

| 클러스터 | TRAIN 고객 | TEST 고객 | n/(n+75) |
|---|---:|---:|---:|
| c0 | 41 | 40 | 0.353448 |
| c1 | 41 | 41 | 0.353448 |
| c2 | 36 | 35 | 0.324324 |
| c3 | 18 | 17 | 0.193548 |
| c4 | 20 | 20 | 0.210526 |
| 전체 | 156 | 153 | — |

Master가 수용한 최소 20개 고객 정책은 경고 기준이며 실행을 막는 hard gate가 아니다. 따라서 TRAIN 18개 / TEST 17개 고객인 c3를 포함한 실행은 계약 위반 없이 완료되었으나, 최소 20개 기준을 충족했다고 서술할 수 없다. 동일 가중 전체 점수의 통계 단위는 고객이다. 5개 클러스터 평균을 다시 동일 가중 평균하면 공식 지표와 달라진다. [S4,S6]

**Fixed λ의 선택 목적함수 O1**은 각 seed에서 해당 클러스터의 DEV target 행을 모아 계산한 MAE를 seed 간 동일 가중으로 평균한 값이며, 최종 TEST의 고객 동일 가중 MAE와 집계 단위가 다르다. 두 단계 모두 기존 계약의 정의를 유지했다. [S4,S11]

Hierarchical λ는 fixed λ에 양의 gain seed 빈도, `n/(n+75)` 및 seed gain 안정성 항을 곱하고 0.05 단위로 반올림한다. n은 실제로 local TRAIN에 참여한 고유 고객 수이다. [S4,S11]

| 모델 | λH c0 | λH c1 | λH c2 | λH c3 | λH c4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DLinear | 0.25 | 0.30 | 0.25 | 0.20 | 0.15 |
| NLinear | 0.20 | 0.25 | 0.20 | 0.15 | 0.10 |
| TiDE | 0.20 | 0.20 | 0.15 | 0.10 | 0.10 |
| TSMixer | 0.00 | 0.05 | 0.00 | 0.00 | 0.00 |
| iTransformer | 0.25 | 0.25 | 0.20 | 0.10 | 0.05 |
| PatchTST | 0.15 | 0.25 | 0.20 | 0.15 | 0.10 |
| NBEATS | 0.25 | 0.25 | 0.25 | 0.10 | 0.10 |
| NHITS | 0.20 | 0.25 | 0.20 | 0.15 | 0.10 |

전체 Full FT/L2 보정 80개 cell에서 Hier λ의 범위는 0–0.30이며, λ=0인 cell은 8개이다. 작은 n의 크기 수축은 K5 raw/fixed 개선이 Hier 결과에 그대로 반영되지 않는 현상을 설명할 수 있는 요소다. 그러나 표본수 항 하나가 관찰된 차이의 원인이라고 분리해 입증한 실험은 아니다. 전체 NTR이 낮아도 iTransformer c4의 NTR은 3/20=15%이고 TSMixer의 활성 c1에서는 6/41=14.634%이므로, 클러스터별 표도 함께 제시한다. [S6,S11]

## 8. sMAPE와 ZERO·저부하 진단

공식 식은 `200|y−ŷ|/(|y|+|ŷ|)`이며 `0/0=0`이다. 음수 예측을 클리핑하지 않고, 실제값 0을 제거·대체하지 않으며, 임의 epsilon을 분모에 넣지 않는다. 실제값이 0이고 예측값이 정확히 0이 아니면 해당 시점의 sMAPE는 예측 크기에 관계없이 200%가 된다. 이는 큰 sMAPE의 수학적 민감도를 설명하면서 동시에 zero target 예측 오차를 공식 점수에 그대로 남긴다. [S4,S14]

| 실제 target 구간 | seed당 target 수 | 고객 동일 가중 비중 | 해당 구간이 있는 고객 |
|---|---:|---:|---:|
| ZERO | 275,689 | 21.4151% | 101 |
| NEGATIVE | 0 | 0% | 0 |
| SMALL_POSITIVE | 132,447 | 12.1529% | 140 |
| OTHER_POSITIVE | 824,504 | 66.4321% | 149 |
| 전체 | 1,232,640 | 100% | 153 |

SMALL_POSITIVE는 고객별 2018–2019 TRAIN 양수 값의 P10 이하인 양수 TEST target이다. TEST로 cutoff를 고른 것이 아니며 TEST에서 비중이 10%일 필요도 없다. ZERO의 pooled target 비중 22.3657%와 공식 고객 동일 가중 비중 21.4151%는 가중 방식이 다르다. [S14]

K5 최종 `TARGET_BIN_CONTRIBUTIONS.csv`의 960행은 **8개 모델 × 10개 방법(8개 neural 방법 + naïve24 + naïve168) × 4개 target bin × 3개 prediction sign**으로 구성된다. 이 CSV에서 다시 합산한 값은 다음과 같다.

- Neural 64개 조합의 ZERO sMAPE 기여: 약 42.83 pp(정확한 범위 42.82992466–42.83012362 pp).
- Full FT/L2 fixed 16개 조합: ZERO 기여 42.83012362 pp.
- 같은 최종 K5 CSV의 naïve24 ZERO 기여: 1.42452342 pp.
- Fixed 16개 조합의 ZERO 기여 차이 41.40560020 pp는 전체 neural−naïve24 sMAPE 차이의 **88.5250–96.4815%**를 차지한다.
- Fixed 16개 조합의 SMALL_POSITIVE sMAPE 기여는 7.57381–10.26274 pp.
- 공식 neural 64개 점수와 bin 기여의 재결합 검사는 64/64 PASS였다. 해당 두 지표의 최대 절대 차이는 약 1.42×10⁻¹⁴였다. Baseline 16개 조합의 기여 합도 본 검토에서 재확인했다. [S8,S14]

이 계산은 이전 K3의 no-fit 수치를 현재 K5에 복사한 것이 아니라 **최종 K5의 neural·baseline aggregate cross-bin을 재합산한 값**이다. 원예측 배열에서 bin을 독립적으로 새로 만들지는 않았다. 음수 예측 총기여와 ZERO target 총기여는 실제값이 0이고 예측값이 음수인 구간에서 겹치므로 단순 합산하지 않는다.

U89·U117·U121·U209의 승인된 TEST target은 모두 0이다. 이는 승인된 평가 target에 대한 분류이며, 특히 U117은 6,744개 target만 있으므로 2021년 전체 8,760시간의 값이 0이었다고 단정할 수 없다. 휴업·폐업·계측 오류 등 원인을 추정하거나 이 업체를 제거한 점수로 공식 결과를 교체하지 않는다. [S14]

이번 sMAPE 작업은 **원래 점수를 유지한 채 ZERO 구간에 차이가 크게 집중된다는 설명을 추가한 것**이다. 이 진단이 모든 neural 오차를 무효화하거나 raw data의 품질을 입증하지는 않는다.

## 9. 기존 max_steps 문의와 이번 학습 예산

이번 K5는 모든 모델을 2000 step으로 실행한 실험이 아니다. K3에서 고정한 모델별 cap을 유지했다. Global cap은 재사용한 과거 Global 학습의 설정이며, K5에서 24개 Global을 새로 학습한 것은 아니다. [S4,S15]

| 모델 | Global cap(과거) | Local cap | Local 완료 | cap 도달 | MONITOR 조기 종료 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DLinear | 5000 | 2000 | 45 | 40 | 5 |
| NLinear | 5000 | 2000 | 45 | 30 | 15 |
| TiDE | 9000 | 3000 | 45 | 11 | 34 |
| TSMixer | 7000 | 3000 | 45 | 18 | 27 |
| iTransformer | 5000 | 3000 | 45 | 26 | 19 |
| PatchTST | 10000 | 4500 | 45 | 14 | 31 |
| NBEATS | 9000 | 4000 | 45 | 29 | 16 |
| NHITS | 9000 | 4000 | 45 | 28 | 17 |

Local 학습 360건 중 196건은 cap에 도달했고, 164건은 MONITOR 기준에 따라 조기 종료되었다. 제공된 curve 진단에서 151/360건의 best step은 cap의 마지막 10% 구간에 위치한다. 이는 향후 예산 민감도를 검토할 근거가 될 수 있다. 다만 cap 도달만으로 미수렴을 입증할 수 없으며, 현재 cap이 EWELD에 최적이라는 뜻도 아니다. 기존 cap과 alpha는 원실험에서 가져온 출발 설정이며, EWELD에서 새로 최적화한 값이 아니다. [S4,S15]

TEST를 이미 관찰한 현재 run의 cap을 변경해 같은 실험으로 덮어쓰지 않는다. 이번 고정 계약에 따른 K3–K5 비교를 먼저 보고하고, 후속 예산 비교는 별도의 개발 계획으로 다루는 것이 적절하다. [S4,S15]

Local fit ledger에 기록된 wall time의 합은 7.932시간이며, 그중 fit time의 합은 7.253시간이다. 실패 시도의 마지막 구간이 계측되지 않은 job이 4개이므로, 해당 job의 누적 비용은 하한으로 해석해야 한다. 예측 worker의 시간은 명령 전체 wall time에 포함되므로 둘을 더해 전체 소요 시간으로 제시하지 않는다. 이번 실행에서는 GPU의 동시 프로세스 사용량을 계측하지 않았으며, GPU를 단독으로 사용한 성능 benchmark로 제시하지 않는다. [S15]

## 10. 메인에서 유지할 주장 범위

**전달 가능한 결론**은 고정된 Spectral K5에서 실행과 집계가 완료되었고, 동일한 153개 고객과 세 seed에서 Global 대비 성능·위험의 절충 및 K3–K5의 분할 민감도를 확인했다는 것이다. K3를 주 결과로 유지한다. [S4,S7]

다음 표현은 현재 근거의 범위를 넘는다.

- 새롭게 관찰한 독립적인 2021 holdout에서 확증했다는 표현: 해당 자료는 B3와 K3에서 이미 관찰했다.
- K만 바꾼 순수한 인과 실험이라는 표현: 고객 소속, 채널 구성, fit 개수 및 계층 보정의 n 등이 함께 달라졌다.
- 세 클러스터링 알고리즘의 예측 강건성을 검증했다는 표현: 앞선 세 방법의 그룹 비교와 실제 예측 실험을 구분해야 한다.
- 유의한 우월성, 새로운 CI·p-value 또는 모든 seed에서 위험이 없다는 표현: 이번 분석은 새로운 유의성 검정을 수행하지 않았으며, 개별 seed에서 악화 사례도 남아 있다.
- 153×3=459개의 독립 고객, 모든 클러스터의 최소 20개 고객 기준 충족, 또는 source audit PASS가 논문 승인을 뜻한다는 표현.

논문 본문을 자동 수정하거나 주 결과를 K5로 교체하지 않았다. 기존 Master decision에 적힌 K5 구현 전 진행률은 과거 기록이므로, 현재 완료율로 인용하지 않는다. [S4]

## 11. 다음 단계

1. 이 패키지의 `02_MASTER_HANDOFF_KO.txt`와 본 보고서, `source_evidence/evaluation/SUMMARY_64.csv` 및 `source_evidence/comparison_k3/SUMMARY_64.csv`를 메인에 전달한다.
2. 메인에서는 K3를 주 결과로 유지하면서 K5를 어느 보조표나 논의에 배치할지 검토한다. Fixed와 hierarchical의 정확도–위험 절충, 개별 seed의 예외 및 최소 그룹의 한계를 어떻게 서술할지 함께 판단한다. 이는 완료된 결과에 대한 해석 작업이며, 추가 실행 허가를 기다려야 한다는 뜻은 아니다.
3. 사용자 PC의 완료 run과 최종 원본 ZIP·receipt·sha256를 보존한다. 이번 실행을 완료하기 위한 추가 Resume나 환경·소스 수정은 필요하지 않다.
4. PC 간 이동이 필요할 경우, compact 보고 ZIP에는 full checkpoint와 prediction이 없으므로 현재 워크스페이스의 full transfer 절차를 별도로 사용하고 원본 데이터도 보존한다. 이번 검토에서는 실행 환경 설치나 Git push를 수행하지 않았다.

## 12. 패키지 구성과 근거 표

- `00_READ_ME_FIRST_KO.txt`: 읽는 순서와 검토 범위.
- `01_COMPLETION_REVIEW_KO.md`: 종합 보고서.
- `02_MASTER_HANDOFF_KO.txt`: 메인 채팅에 전달할 요약문.
- `tables/`: 핵심 표와 현재 K5 수치로 계산한 sMAPE gap·budget 표.
- `source_evidence/`: 첨부 ZIP에서 변경 없이 복사한 계약, 실행 상태, 평가 및 보정 표.
- `review/`: 원본 무결성, 복구 대조, 독립 집계 산술 및 분야별 검토 JSON.
- `appendices/`: 복구, 전체 성능 및 과학적 범위에 관한 상세 보고서.
- `figures/`: 표를 바탕으로 작성한 기술적 비교 그림이 있는 경우 수록.
- `provenance/`: 원본 receipt·sha256 및 원본 export manifest.
- `HANDOFF_MANIFEST.json`: 전달 패키지에 포함된 각 파일의 byte 수와 SHA256.

| 근거 번호 | 패키지 내부 파일 | 용도 |
|---|---|---|
| S1 | provenance/INPUT_RESULT.receipt.json; INPUT_RESULT.zip.sha256; review/ARCHIVE_INTEGRITY_AND_COMPLETION.json | 원본 검증·누락 범위 |
| S2 | source_evidence/RUN_STATUS.json; TRAIN_DEV_STATUS.json; JOB_REGISTER.json | 실행 상태 |
| S3 | source_evidence/EXECUTION_AUDIT.json | 실행 감사 19개 항목 |
| S4 | source_evidence/MASTER_DECISION.json; EXECUTION_CONTRACT.json | 지시 범위·고정 설정 |
| S5 | source_evidence/evaluation/SUMMARY_64.csv; CUSTOMER.csv | 공식 주 결과·고객 위험 |
| S6 | source_evidence/evaluation/SEED_SUMMARY.csv; CLUSTER_SUMMARY.csv | seed·cluster의 한계 |
| S7 | source_evidence/comparison_k3/SUMMARY_64.csv; SEED_SUMMARY.csv; K5_METHOD_CONTRASTS_SUMMARY.csv; COMPARISON.json | K3/K5·방법 비교 |
| S8 | review/AGGREGATE_ARITHMETIC_REVIEW.json | 독립 수치 집계 대조 |
| S9 | review/RECOVERY_COMPARISON.json; appendices/RECOVERY_REVIEW_KO.md | 이전·최종 결과 대조 |
| S10 | source_evidence/TEST_SUPPORT.json; evaluation/SUPPORT.json | 지지집합 |
| S11 | source_evidence/calibration/COEFFICIENTS.csv; CALIBRATION.json | 보정 계수 |
| S12 | source_evidence/evaluation/SEASONAL_SUMMARY.csv | naïve baseline |
| S13 | source_evidence/K3_K5_TEST_SUPPORT_AUDIT.json | 실제 key·target의 동일성 기록 |
| S14 | source_evidence/evaluation/NOFIT_DIAGNOSTIC.json; NOFIT_RECONCILIATION.csv; TARGET_BIN_CONTRIBUTIONS.csv; TARGET_SUPPORT_COMPOSITION.csv; TEST_TARGET_FACTS.csv; TRAIN_P10_THRESHOLDS.csv | sMAPE·zero·저부하 |
| S15 | source_evidence/TRAINING_COST.csv; VALIDATION_CURVE_DIAGNOSTIC.csv; BUDGET_DIAGNOSTIC.json | 예산·시간·한계 |

모든 수치는 추가 예측 없이 첨부된 최종 결과의 기존 기록을 읽거나 집계한 것이다. 원자료에 대한 추측, 논문 승인 또는 새로운 실험 결과를 포함하지 않는다.
