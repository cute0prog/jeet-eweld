# EWELD 군집 결과 검토 및 다음 작업 지시

**결정: EWELD 추가 검증은 기존 Spectral K=3, 군집 seed=42, 66/48/42개 배정을 유지하고 8모델·3개 학습 seed 비교로 진행한다.** K=5의 최소 군집 18개는 실행 불가 사유가 아니다. 이번 결정은 K=3의 구조·기존 실험과의 연속성·필요 계산량을 함께 고려한 것이다.

기준일: 2026-12-05, Asia/Seoul. 담당: Master → EWELD/B 전담. 논문의 전체 구성과 세 데이터셋 결과를 통합하는 방식은 사용자의 다음 요청까지 보류한다. 이번 문서는 실제 예측 결과가 아닌 검토와 실행 도구 제작 지시다.

## 1. 실제 확인한 범위

수신한 `JEET_EWELD_CLUSTER_COMPARE_REVIEW_AND_MASTER_HANDOFF_V1.zip`은 2,616,472 bytes, 50개 항목이다. 외부 전달본의 49개 payload, 내부 원 결과의 54개 payload, 입력 9개 및 실행 소스 17개를 확인했다. Master 독립 무결성 검사 193개와 TRAIN W168·저장 label 기반 수치 검사 140개가 모두 통과했다. 전달 보고서가 자체 보고한 213개·1,195개 검사와 이번 Master의 193개·140개 검사는 별개이며 중복 합산하지 않는다.

새로운 군집 적합, 신경망 학습·추론, 미래 원시 전력값 및 오차 계산은 하지 않았다. 기존 준비 포인터, membership CSV, baseline summary, 새 비교표의 K3 열은 대상별로 동일하다. 확인 범위는 현재 준비본과 비교 패키지이며, 원자료·889개 준비 캐시 전부를 다시 읽은 감사는 아니다.

근거: `evidence/EWELD_INTEGRITY_RUNTIME_MASTER_REVIEW.json`, `evidence/EWELD_MASTER_CLUSTER_NUMERIC_REVIEW.json`; 수신본의 `recorded/INPUT_SNAPSHOTS.json`, `tables/customer_memberships_seed42.csv`.

## 2. K=3 유지 판단

| 분할 | 군집별 대상 수 | 최소 | 군집 크기 CV | 같은 W168·Euclidean silhouette | 군집 seed 안정성 |
| --- | --- | ---: | ---: | ---: | --- |
| 기존 Spectral K3 | 66 / 48 / 42 | 42 | 0.1961 | 0.261986 | 기존 기록: 42 대비 123·777 모두 ARI=1 |
| Spectral K5 | 41 / 41 / 36 / 18 / 20 | 18 | 0.3252 | 0.172560 | 새 저장 label: 세 쌍 모두 ARI=1 |
| row-z K-means K5 | 14 / 12 / 19 / 20 / 91 | 12 | 0.9631 | 0.020509 | 평균 ARI=0.9498 |
| correlation K-medoids K5 | 18 / 8 / 16 / 16 / 98 | 8 | 1.0762 | −0.000125 | 평균 ARI=0.8429 |

CV는 군집 크기의 상대적 불균형을 보여준다. 같은 입력 공간의 silhouette는 해당 기하학에서의 분리도를 보여준다. 현재 K3는 큰 군집 하나에 거의 모든 대상이 쏠린 구조가 아니며, K5보다 상대적 규모 균형이 좋다. K3와 K5의 silhouette 차이는 K3 유지에 도움이 되는 구조적 근거지만, 최적 K 또는 예측 우위를 입증하는 결과는 아니다.

각 방법 고유 공간에서 row-z K-means의 silhouette는 0.265167, correlation K-medoids는 0.447963이다. 공간과 거리가 다른 값을 직접 순위화하지 않으며, 공통 W168 점수가 낮다는 이유로 두 방법을 실패라고 부르지 않는다. 이번 시간 범위에서는 Spectral 한 가지를 대표로 채택한다.

K5는 K3의 큰 군집만 나눈 결과도 아니다. 실제 교차표는 다음과 같다.

| 기존 K3 | K5 C0 | K5 C1 | K5 C2 | K5 C3 | K5 C4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0, 66개 | 0 | 34 | 31 | 0 | 1 |
| C1, 48개 | 41 | 7 | 0 | 0 | 0 |
| C2, 42개 | 0 | 0 | 5 | 18 | 19 |

두 분할의 ARI는 0.527222다. 일부 경계가 이동하므로 K5 변경은 기존 K3 실험의 단순한 규모 확대가 아니다. n=18·20 군집에는 평일 정오 mean-ratio 0.7376/1.5477, 일요일/평일 비율 0.9011/0.6765의 패턴 차이가 있다. 이는 세분화의 의미를 보여주지만 추가 local 모델의 예측 이득은 아직 검증하지 않았다.

따라서 본 비교는 K3에서 완결한다. K5와 다른 두 기법의 군집 결과는 구조 비교 자료로 보존하고, 추가 K5 예측을 필수 작업으로 추가하지 않는다.

근거: `evidence/EWELD_MASTER_CLUSTER_COMPARISON.csv`, 수신본의 `tables/MASTER_COMPARISON.csv`, `tables/k3_to_spectral_k5_recomputed.csv`, `tables/small_spectral_clusters_profile_summary.csv`, `recorded/BASELINE_STABILITY_DIAGNOSTICS.json`.

## 3. 20개 기준과 데이터셋 간 K

사용자의 최신 지시에 따라 군집당 20개는 경고 기준이다. “18개라서 별도 승인을 받아야 한다”, “20개 미만이면 K3로 자동 변경한다”는 과거 정책을 다음 실행에 적용하지 않는다. 임의로 5개·10개 등의 새로운 공통 하한도 만들지 않는다. 실행 가능성은 실제 학습·monitor·DEV 창, 모델 차원, 전이 호환성 및 유한 예측 산출로 확인한다.

과거 JSON의 `minimum_cluster_customers=20`과 `MAIN_SELECTION_PENDING`은 실행 당시 기록으로 그대로 보존한다. 새 결정 파일이 현재 방향을 명시한다. 기존 fingerprint를 맞추려고 옛 JSON을 고치거나 과거 정책을 소급해 없애지 않는다. Spectral의 `n_neighbors=20`은 군집 최소 인원과 다른 설정이다.

원 실험 및 VEA의 K5와 EWELD의 K3가 다르다는 사실은 명시해야 한다. 동일 K는 설정 하나를 통제하지만 자료량·난이도·통계적 충분성을 같게 만들지는 않는다. 현재 목적은 데이터셋별 고정된 대표 분할 안에서 Global→cluster 적응과 수축 절차를 비교하는 것이다. EWELD 내부의 모든 모델·학습 방식·seed에는 같은 K3 배정을 사용한다. VEA는 이미 정한 Spectral K5·표본 정책을 유지한다.

## 4. 다음 비교 범위

| 항목 | 지시 |
| --- | --- |
| EWELD 대상 | 현재 고정 pretest 156개, 군집 66/48/42 |
| 군집 | 기존 Spectral K3, cluster seed42, 재군집 없음 |
| 모델 | DLinear, NLinear, TiDE, TSMixer, iTransformer, PatchTST, NBEATS, NHITS |
| 학습 seed | 42, 123, 777; 군집 seed와 구분 |
| 학습 상태 | Global + 각 군집 Scratch/FullFT/L2-SP |
| 보고 출력 | Global, Scratch, FT Raw/Fixed/Hierarchical, L2-SP Raw/Fixed/Hierarchical |
| 시간 설정 | 현재 EWELD H=504h, 예측 24h, origin 간격 24h |
| 분할 | TRAIN 2018–2019 / MONITOR 2020H1 / DEV 2020H2 / TEST 2021 |
| 단위 | 15분 구간 에너지 kWh 네 개 합 → 시간 에너지 kWh |
| 독립 B5 | 사용자 지시대로 보류; 학습량 점검은 8모델 과정 안에서 수행 |

8개 모델과 8개 출력은 다른 축이다. Fixed와 Hierarchical은 기존 예측의 수축 출력이므로 별도의 신경망 fit이 필요하지 않다. 총 학습 상태는 K3에서 8×3×(1+3×3)=240개, K5에서 384개다. K3가 상태 수 기준 37.5% 적다. 이 비율은 wall time 절감 보장이 아니며 모델별 학습·추론·취합 시간을 실제로 측정해야 한다.

시간이 부족하면 새로운 K·추가 seed·넓은 hyperparameter 탐색보다 현재 8모델·3seed 비교의 완결성을 우선한다. 한 seed 결과를 먼저 확보할 수 있지만 이를 최종 3seed 신뢰도 및 성능 결과로 표시하지 않는다. 실제 미완료는 상태표에 남긴다.

## 5. 기존 DLinear 재사용의 조건

기존 B3·B4의 수용은 유지한다. 다만 현재 준비본은 `source_identity_is_new_local_archive_not_prior_B1_zip=true`인 새 로컬 archive에서 생성됐다. 대상 수와 K3 크기가 같다는 사실만으로 과거 checkpoint·예측값을 새 실험에 결합할 수 없다. 압축 파일 hash 차이 자체가 전력값 차이를 뜻하는 것도 아니다.

재사용은 관련 원값·mask·시간창, membership와 순서, H·scaler·모델/seed, 학습 설정·선택 checkpoint, 예측 키·단위·보정 규칙의 호환성이 확인된 부분에 한한다. 경로 또는 ZIP 포장 방식만 달라졌다면 내부 산출물 identity를 근거로 판단한다. 새 코호트·시간창으로 바뀐 결과를 같은 run으로 표시하지 않는다.

모든 DLinear 3seed×10상태가 정확히 재사용 가능하면 신규 학습은 210상태가 될 수 있다. 현재 자료만으로 210개라고 확정하지 않는다. 해당 산출물이 없다면 새 준비본에서 수행하고, 기존 B3 결과는 기존 근거로 보존한다. 이 확인 때문에 이미 승인된 B3/B4의 원자료 전수 감사나 완료 통계 계산을 다시 요구하지 않는다.

근거: 수신 원 결과의 `input_evidence/.local/CURRENT_PREPARATION.json`, `preparation_identity.json`, `evidence/EWELD_INTEGRITY_RUNTIME_MASTER_REVIEW.json`.

## 6. 학습량·수축·평가의 핵심 규칙

원 승인 설정의 모델별 cap과 alpha는 시작 참고값으로 사용한다. 외부자료 최적값이라고 표현하거나 모든 모델에 같은 alpha=1e−4를 복사하지 않는다. 별첨 contract와 전담 프롬프트에 모델별 값이 있다. 같은 모델 안에서 Scratch/FT/L2의 local cap·monitor·early-stop 기준은 맞추고, native best checkpoint를 복원한다. cap 도달만으로 미수렴이라고 판단하지 않는다. `best_step/end_step/cap/stop_reason`, 후반 monitor 변화 및 실제 시간으로 필요한 모델만 제한적으로 점검한다.

EWELD 현재 H504를 유지한다. VEA H168 또는 원 논문의 모델별 H336–840을 조용히 가져오지 않는다. 실제 형상·메모리 문제로 변경이 필요하면 DEV 단계의 별도 버전으로 기록하고 기존 결과 재사용 여부를 다시 판단한다.

FT와 L2-SP는 각자 자신의 DEV 예측으로 lambda를 구한다. 신뢰도 size factor의 n은 실제 local 학습 대상 수이며, 전원이 참가하면 66/48/42다. 2021 평가 가능 대상의 65/47/41 또는 시간창 수로 바꾸지 않는다. n0=75일 때 각각 0.468085/0.390244/0.358974다. K5에서는 n18·20의 factor가 0.193548/0.210526로 더 작아진다. 이는 K 변경이 적응과 수축을 함께 바꾸는 이유이며, 기대 성능 방향에 맞춰 K나 n0를 고르는 근거로 사용하지 않는다.

MAE를 주 지표로 유지하면서 RMSE·sMAPE·개별 대상 손해·severe 손해·군집/월/seed별 결과를 함께 남긴다. 평균이 좋아지고 일부 대상이 나빠지는 경우, 또는 수축으로 손해 대상이 줄지만 평균 MAE가 높아지는 경우 모두 보고할 수 있도록 자료를 수집한다. 24h/168h seasonal-naive도 동일한 평가 키에 계산한다.

현재 EWELD의 released-value mask, history 95% 조건, masked_no_imputation 및 데이터 adapter를 유지한다. VEA의 “원 15분 4개 모두 비음수, history 전부 유효” 규칙을 EWELD에 덮어쓰지 않는다. 0값·미래 전부0인 대상을 임의로 제거하지 않는다. KEPCO 단위 확인은 이미 종결됐으므로 재질문하거나 수치를 변환하지 않는다.

2021은 기존 B3에서 이미 평가했다. 후속 설정을 DEV에서 고정하더라도 동일 2021의 추가 비교는 사후 외부 확장/민감도 분석이다. 새 미관측 holdout으로 표현하지 않는다. W168는 2018–2019 TRAIN에서 만들었지만 대상군 선정에는 2020 presence도 사용했으므로 전체 선정 절차를 TRAIN-only라고 쓰지 않는다.

## 7. 전담 채팅에 전달할 작업

동봉한 `PROMPT_EWELD_8MODEL_K3_NEXT_TOOLS_20261205_V1.txt`를 기존 EWELD/B 전담 채팅에 붙여 넣고 이 Master ZIP을 첨부한다. 전담은 현재 소스와 준비 cache를 사용하여 실행 도구 ZIP 한 개를 만든다. 새 채팅일 때만 현행 EWELD 실행 소스/운영 패키지도 직접 첨부한다. 이 군집 자료는 예측 엔진 전체를 포함하지 않으므로 보이지 않는 실행 코드를 존재한다고 가정하지 않는다.

전담 산출: `JEET_R1_EWELD_K3_8MODEL_FORECAST_TOOLS_V1.zip`. 설치·형상 점검·학습·DEV 보정·고정 후 평가·재개·취합 명령을 명확히 구분한다. 기존 동작하는 도구가 있으면 확장하며 동일 단계의 새 승인 대기는 만들지 않는다. 현재 Master 결정은 작업 방향 확정이며 이 파일 자체가 사용자 PC에서 모델을 실행하는 것은 아니다.

현재 확인된 경로는 D:\jeet_eweld 및 D:\jeet_eweld\eweld\.venv_paper310\Scripts\python.exe다. 클러스터링은 CPU-only였으므로 실제 Torch/NeuralForecast/CUDA/GPU 학습 호환성은 짧은 로컬 예측 점검에서 확인한다. 원 Git 실행 snapshot은 보존하고 후속 commit/Push 성공을 추정하지 않는다.

## 8. 리뷰 진행 상태

| 이슈 | 현재 상태 | 다음 증거 |
| --- | --- | --- |
| R4.1 비교 학습 방식 | 기존 A4 8모델·3seed 통제 비교 수용 유지 | 원고·답변서 반영; 새 EWELD 비교는 별도 추가 근거 |
| R4.5 외부 일반화 | B3/B4 수용 유지, VEA 준비 수용, EWELD 군집 비교 수용·K3 확정 | EWELD/VEA 8모델 실제 예측 결과와 범위·한계 |
| R4.6 군집 의존성 | 원 T04/T05 및 외부 구조 비교 수용 | 단일 대표 분할의 예측 결과; 세 방법 예측 강건성은 미검증 |
| R4.4 Reliability | 원식·기전과 기존 분석 유지 | 실제 학습 n·계수·정확도/위험 절충 출력 |

새 EWELD/VEA 8모델 예측 결과가 도착한 것으로 처리하지 않는다. C4 실제 결과 수용 상태, 원10seed, A4/B3/B4/C_UNIT 및 12월11일·14일 제출 목표는 그대로 유지한다. 논문 구성 변경 판단은 사용자의 별도 메시지 이후에 수행한다.
