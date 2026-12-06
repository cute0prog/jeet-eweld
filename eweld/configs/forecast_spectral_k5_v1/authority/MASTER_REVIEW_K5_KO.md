# JEET R1 — EWELD 무학습 진단 검토 및 K5 진행 방향

기준일: 2026-12-05, Asia/Seoul  
원고: EETE-D-26-03518  
제목: Company-level industrial electricity forecasting with global-to-cluster adaptation and prediction shrinkage

## 1. Master 판정

**현재 EWELD K3 결과의 수용을 유지하고, 이번 무학습 오차 진단을 수용한다. 다음 업무는 저장 Spectral K5 배정을 사용하는 보충실험 실행기 제작이다.** 이번 검토에서 기존 K3 결과를 취소하거나 재학습해야 할 산술·계보 불일치는 발견하지 않았다. K5는 기존 K3를 보존하는 군집 수·분할 민감도 실험으로 진행한다.

상태는 다음과 같이 구분한다.

| 작업 | 이번 검토 후 상태 |
|---|---|
| EWELD Spectral K3, 8모델·3seed 결과 | 기존 수용 유지 |
| 기존 예측을 사용하는 sMAPE/MAE 무학습 진단 | 결과 및 해석 수용 |
| K5 저장 배정·실제 코드·설정 확보 | 준비 완료 |
| K5 실행기 | 제작 필요; 현재 첨부에는 구현된 실행기가 없음 |
| Global 24개 재사용 | metadata 일치 후보; PC의 실제 binary·학습 입력 검증은 아직 0개 |
| K5 신규 local 학습 | 미실행, 0/360 |
| VEA 실제 예측 결과 | 이번 입력에서 검토한 결과 없음; 기존 대기 상태 유지 |
| 원고·보충자료·답변서 | 이 검토에서는 수정하지 않았으며 반영 작업이 남음 |

이미 완료된 동일 NOFIT을 반복 실행할 필요는 없다. 원 배열 전체를 다시 올리는 것을 다음 작업의 선행조건으로 추가하지 않는다. 이번 Master 검토는 새 학습·모델 추론·CI·p-value 계산을 수행하지 않았다.

## 2. 실제로 검증한 자료와 범위

수신 파일은 `JEET_EWELD_NOFIT_REVIEW_AND_K5_NEXT_PLAN_20261205_V1(1).zip`이다.

- 크기: 1,985,800 bytes.
- SHA-256: `c0413f26008f7a92f98c558278e799ce3a2a912e3f3660218722027025bb44c5`.
- 현재 ZIP: 203개 멤버, manifest를 제외한 202개 payload의 크기·SHA-256·경로·CRC 일치.
- K5 원 plan manifest의 136개 payload와 실제 수집 source 121개가 포함되어 있으며 bytes가 일치.
- 이전에 수용한 K3 원 결과 ZIP을 직접 재해시하고, 이번 자료의 source·Global metadata·입력 identity 목록을 대조했다.
- 이번 Master는 포함된 **960행 집계 기여표**, 80행 지표, 128개 neural–naive 비교, 512개 target 구간 차이와 4/149고객 분해를 검산했다. 원 K3 결과와 지표도 대조했다.
- 이전 수용 K3의 240개 TEST prediction-bank manifest 등을 읽어 14,996개 입력 identity 기록을 대조했다. 이것은 **14,996개 원 binary를 새로 재해시했다는 뜻이 아니다.**

전담 B 채팅은 원 NOFIT ZIP의 440,640개 고객·seed·교차 bin 행을 독립 재구성했다고 보고했다. **그 대형 원표와 원 NOFIT ZIP 자체는 이번 2MB 검토 묶음에 없으므로, 이번 Master가 440,640행을 다시 전부 계산했다고 쓰지 않는다.** 실제 target/prediction NPZ, TRAIN 원값, checkpoint binary도 이번 첨부에 없다. 정확한 배열 동일성과 원 TRAIN P10 계산은 사용자 PC 실행 기록으로 확인한 범위다.

이 범위 구분은 현재 진단을 사용하지 못한다는 뜻이 아니다. 첨부된 집계표·출처 기록과 이전 수용 K3 결과 사이에 불일치가 없고, 핵심 설명에 필요한 기여합이 일치한다. 상세 근거는 패키지 `evidence/`의 세 검토 기록에 보존했다. [E1–E3]

## 3. sMAPE 격차에 대해 새로 확인된 사실

### 3.1 정확한 0 target은 네 업체만의 현상이 아니다

공식 집계는 각 고객에서 seed별 지표를 평균한 뒤 153개 고객을 동일 가중으로 평균한다. 서로 다른 고객의 모든 시간행을 한꺼번에 pooling하지 않는다.

| 승인 TEST target 구간 | seed당 target 수 | 고객 동일 가중 비중 | 해당 구간이 있는 고객 수 |
|---|---:|---:|---:|
| 정확한 0 | 275,689 | 21.415062% | 101 |
| 음수 | 0 | 0% | 0 |
| 작은 양수 | 132,447 | 12.152858% | 140 |
| 그 외 양수 | 824,504 | 66.432080% | 149 |
| 전체 | 1,232,640 | 100% | 153 |

고객 수는 구간 간 중복되므로 합산하지 않는다. 작은 양수는 각 고객의 TRAIN 양수 P10을 사용한 `0 < y ≤ P10`이다. 임계값의 수치 계산에 TEST 값을 사용하지 않았다. 진단 설계 자체는 TEST 결과를 관찰한 뒤의 사후 분석으로 구분한다. 이번 Master가 원 TRAIN에서 P10을 다시 계산한 것은 아니지만, 첨부된 threshold metadata와 target 구성은 일치했다. 이번 153개 고객은 모두 TRAIN 양수가 있어 P10이 정의되어 있다.

단순 시간행 pooling으로 계산한 0 비중은 **22.365735%**다. 논문에서 공식 지표의 기여를 설명할 때는 고객 동일 가중 수치 **21.415062%**를 사용한다. 두 수치를 같은 분모처럼 쓰지 않는다. [E2, E4]

### 3.2 0 target에서 작은 비영 예측도 점별 sMAPE 200%가 된다

현재 코드의 점별 정의는 다음과 같다.

\[
s(y,\hat y)=\frac{200|y-\hat y|}{|y|+|\hat y|},\qquad s(0,0)=0.
\]

따라서 실제값이 0이고 예측이 0이 아니면 오차의 절대 크기와 관계없이 점별 sMAPE는 200%다. 예를 들어 실제값 0kWh에 예측값 0.01kWh라면 절대 오차는 0.01kWh이지만 점별 sMAPE는 200%다. 이는 산식의 직접적인 결과다.

이번 PC 진단 기록과 반환 기여표에서는 **64개 신경망 출력 모두 정확한 0 target에서 정확한 0 예측을 하지 않았다.** 64개는 8개 모델 × 8개 출력 조합이며, 서로 다른 학습 알고리즘이 64개라는 뜻은 아니다.

| 항목 | sMAPE 기여 |
|---|---:|
| 모든 신경망 출력의 0 target 구간 | 42.830124pp |
| 24시간 seasonal naive의 같은 구간 | 1.424523pp |
| 위 구간에서 발생한 neural − naive 차이 | **41.405600pp** |
| 전체 64개 neural–naive 격차에서 0 구간이 차지하는 비율 | **77.94–96.50%** |
| FT/L2-SP Fixed 16개 출력으로 제한한 비율 | **85.95–96.50%** |

마지막 두 비율은 **전체 sMAPE 값에서의 비율이 아니라 두 방법의 sMAPE 차이에 대한 기여 비율**이다. pp는 퍼센트포인트다. [E2, E4]

0이 많은 시계열에서 sMAPE 해석에 주의가 필요하다는 일반적 배경은 AutoGluon 공식 문서에도 명시되어 있다. 이 참고문헌을 현재 프로젝트가 AutoGluon으로 평가되었다거나 두 구현의 0/0 처리가 같다는 근거로 사용하지 않는다. 현재 산식과 0/0 처리는 프로젝트 코드와 실행 기록을 따른다. [W1]

### 3.3 MAE 개선과 sMAPE 악화가 함께 나타나는 실제 사례

TiDE L2-SP Fixed와 24시간 seasonal naive의 비교는 다음과 같다.

| 지표 | TiDE L2-SP Fixed | 24시간 seasonal naive | neural − naive |
|---|---:|---:|---:|
| MAE (kWh) | 52.629814 | 59.727290 | −7.097476 |
| sMAPE (%) | 73.104136 | 28.489367 | +44.614769pp |

| target 구간 | 전체 MAE 차이에 대한 기여 (kWh) | 전체 sMAPE 차이에 대한 기여 (pp) |
|---|---:|---:|
| 정확한 0 | +0.587343 | +41.405600 |
| 작은 양수 | +0.358108 | +4.118967 |
| 그 외 양수 | −8.042928 | −0.909798 |
| 전체 | **−7.097476** | **+44.614769** |

표의 기여는 원 153개 고객의 분모를 유지하므로 구간별 합이 전체 차이와 맞는다. 구간 안에서만 정규화한 조건부 평균과 다르다. 표시 반올림으로 마지막 자릿수 합이 다를 수 있다.

그 외 양수 구간에서 줄어든 절대 오차가 전체 MAE를 낮췄지만, 정확한 0 재현에서는 단순 기준모형이 유리했다. 이 사례의 전체 sMAPE 격차 중 0 구간의 몫은 **92.8069%**다. 전체 평균 MAE의 비율로 계산한 감소율은 **11.8831%**이며, 고객별 상대 gain의 평균과 구분한다.

이 결과는 MAE와 sMAPE 중 하나를 잘못 계산했다는 증거가 아니다. 동시에 “sMAPE 악화는 모두 지표 탓이므로 예측의 한계가 없다”는 주장도 뒷받침하지 않는다. 현재 신경망 출력이 0을 정확히 재현하지 못한 사실과, 지표가 그 차이에 반응하는 방식을 함께 보고한다. [E2, E4]

## 4. 기존 설명에서 유지·보완할 점

### 네 고객의 관측 범위

| 고객 | 승인 TEST target 수 | 반환 진단의 관측 사실 | TRAIN 양수 시간 수 |
|---|---:|---|---:|
| U89 | 8,760 | 승인된 TEST target이 모두 0 | 16,817 |
| U117 | 6,744 | 승인된 TEST target이 모두 0 | 7,074 |
| U121 | 8,760 | 승인된 TEST target이 모두 0 | 17,520 |
| U209 | 8,760 | 승인된 TEST target이 모두 0 | 13,936 |

앞선 Master 검토에서는 naive MAE=0이라는 집계만으로 target 전체가 0이라고 단정하지 않았다. 이번 진단에서는 승인된 TEST target의 값에 대한 PC 기록이 추가되었으므로 **그 평가 범위 안에서 모두 0이었다**고 설명할 수 있다. U117의 6,744개를 달력 연도 전체 8,760시간으로 확대하지 않는다. 휴업, 계측 오류, 자료 가공 중 무엇이 원인인지는 확인되지 않았다.

네 고객의 sMAPE 차이 기여는 모든 신경망에서 **5.228758pp = 4×200/153**다. TiDE L2-SP Fixed의 총 격차 44.614769pp 중 약 11.72%다. 나머지 149개 고객은 원 153개 분모에서 39.386011pp를 기여한다. 그 안에 정확한 0 target을 가진 다른 97개 고객이 있다. 네 고객을 제외한 별도 주 결과는 만들지 않는다. [E2, E4]

### 음수 예측과 중복 계산

이번 승인 TEST target에는 음수가 없지만 신경망 예측에는 음수가 있다. TiDE L2-SP Fixed의 고객 동일 가중 음수 예측 비중은 11.913562%, 해당 sMAPE 기여는 23.827123pp다. 이 기여는 0 target 구간과 겹친다. **0 구간 42.830124pp에 음수 예측 기여 23.827123pp를 더하면 이중 계산이다.** 첨부된 target 구간 × 예측 부호 교차표를 사용한다.

### TSMixer 및 연간 평균의 한계

TSMixer의 FT/L2-SP Hierarchical은 모든 K3 군집에서 λ=0이고, 사용자 PC의 배열 비교 기록도 Global과 같은 TEST 예측임을 보인다. 이는 학습 실패와 구분해야 한다. 18개 전이 학습 상태는 완료됐고, Global로 완전히 수축된 결과다. 전이 가능한 parameter 원소 비율은 K3 군집에 따라 약 64.79/71.67/74.30%였지만, 이것을 raw 성능 악화의 유일한 원인으로 단정하지 않는다.

월별·seed별 예외도 유지한다. TSMixer Fixed는 2021년 2월 Global보다 약간 높은 MAE였으며, TiDE raw는 10월에 악화가 남는다. 연간 seed 평균에서 손해가 없는 모델도 개별 seed에서 손해가 발생할 수 있다. 이번 진단은 이 예외들을 삭제하거나 모든 고객에 대한 개선 보장으로 바꾸지 않는다. [E2, E4]

## 5. K5 추가실험을 진행할 이유와 질문

**K5 한 가지를 먼저 진행하는 것이 현재 일정과 리뷰 대응 범위에 적절하다.** 지금 EWELD K3에는 비교 학습 방식과 3seed 결과가 이미 있고, sMAPE 차이에 대한 무학습 설명도 확보했다. 다음 보충은 저장된 Spectral K5를 사용해 군집 수·실제 배정이 달라졌을 때 평균 정확도, 전이 손해, 수축 계수의 경향이 얼마나 유지되는지 확인한다.

주요 질문은 네 가지다.

1. Global 대비 local Raw/Fixed/Hierarchical의 MAE와 고객별 손해 경향이 K5에서도 유지되는가?
2. Full-FT와 L2-SP의 혼재된 순위가 달라지는가? 작은 차이를 일관된 우위로 확대하지 않는다.
3. 작은 군집의 size factor가 낮아져 Hierarchical이 Global에 더 가까워지는가? 그때 정확도와 위험의 절충이 어떻게 달라지는가?
4. TSMixer의 전이 가능한 parameter 비율, raw 결과, λ=0 여부가 새 채널 수에서 어떻게 변하는가?

K3와 K5는 실제 membership이 달라지고 완전한 중첩 분할도 아니다. 학습되는 local 모델 수, 일부 모델의 입력 채널 수와 전체 계산량도 바뀐다. 따라서 **군집 수·분할을 바꾼 민감도**로 해석하고, 순수 K만의 인과효과나 다른 군집 알고리즘보다의 우월성을 입증했다고 쓰지 않는다.

### K5가 sMAPE를 해결할 것이라는 전제는 두지 않는다

같은 고객·target·가중을 유지하고, K5에서도 모든 0 target에 계속 0이 아닌 값을 예측한다면, 0 구간의 sMAPE 기여만 **42.830124pp**다. 이는 24시간 naive의 전체 sMAPE **28.489367%**보다 크다. 이 조건에서는 나머지 구간의 오차가 0이어도 naive의 전체 sMAPE보다 낮아질 수 없다.

이것은 조건부 산술이다. 아직 실행하지 않은 K5가 반드시 비영 예측을 낸다는 뜻은 아니다. K5의 목적을 sMAPE 순위 뒤집기로 정하지 않고, 같은 지표와 평가집합을 유지해 결과를 해석한다. 현재 결과를 보고 clipping, epsilon, 0 제거, 고객 제외 또는 새 0 예측 규칙을 추가하는 것은 이번 보충 범위에 포함하지 않는다. 별도 예측 방법을 연구하려면 새 방법과 개발 절차로 구분해야 한다.

## 6. K5 고정 실험 범위

| 항목 | 고정할 내용 |
|---|---|
| 분할 | 저장 Spectral NN K5, 군집 seed 42; 재군집화 없음 |
| TRAIN 고객 | 동일 156개, 41/41/36/18/20 |
| TEST 고객 | 기존 적격 153개; 새 K5에도 exact key/target 동일성 확인 |
| 모델 | DLinear, NLinear, TiDE, TSMixer, iTransformer, PatchTST, NBEATS, NHITS |
| 학습 seed | 42, 123, 777 |
| 입력/예측/stride | 504시간 / 24시간 / 24시간 |
| 기간 역할 | TRAIN 2018–2019, MONITOR 2020H1, DEV 2020H2, TEST 2021 |
| 자료 처리 | 현행 kWh 합산, released-value mask, history 95%, 완전한 target, signed/zero 보존, 무대치 |
| 모델 설정 | 현재 모델별 cap, alpha, 학습률, batch, sampling, scaler, scheduler, early stop 유지 |
| 수축 | n0=75 유지; K5 실제 TRAIN 참여 수 및 새 DEV 예측으로 FT/L2 각각 보정 |
| Global | 24개 의존성·binary 검증 후 재사용 |
| 신규 local fit | 8 × 3 × 5 × 3학습방식 = **360** |
| 전체 논리 학습 상태 | Global24 + local360 = **384** |
| DEV 계수 | 8 × 2방법 × 5군집 = **80 cells** |
| 예상 결과행 | 전체64 / seed192 / cluster320 |

K3의 총 240상태와 K5의 총 384상태 차이가 144라고 해서 144개만 새로 학습하는 것은 아니다. K5의 새로운 membership에 대한 **local 360개**가 필요하다. K3 local 가중치나 λ에 K5 label만 붙여 재사용하지 않는다.

### 18개 군집의 실행 가능성

기존 K3 frozen TRAIN support를 저장된 K5 배정에 조인한 결과는 다음과 같다. 이는 이번에 K5 학습 bank를 새로 생성한 결과가 아니라, 이미 수용된 TRAIN 지원 metadata를 재집계한 값이다.

| K5 군집 | TRAIN 참여 고객 | 기존 TRAIN의 고객-origin 창 수 | 기존 진단 TEST 고객을 K5에 배정한 수 |
|---|---:|---:|---:|
| 0 | 41 | 29,067 | 40 |
| 1 | 41 | 29,068 | 41 |
| 2 | 36 | 25,523 | 35 |
| 3 | 18 | 12,762 | 17 |
| 4 | 20 | 14,179 | 20 |

최소 20은 경고이며 18개 군집을 자동 제외·병합할 이유가 아니다. **n=18**은 실제 TRAIN 참여 수로 사용할 후보이며 TEST의 17을 수축 n으로 사용하지 않는다. 새 K5 bank의 실제 참여 수·shape·유효 창 검증은 실행 단계에서 수행한다. 창 12,762개를 12,762개 독립 고객 또는 독립 관측 표본으로 해석하지 않는다. [E3]

## 7. 실행기 제작 지시서에 추가할 명확화

첨부된 전담 설계의 핵심 방향은 수용한다. 후속 구현에서는 아래 항목을 명확히 해야 한다.

1. **원 K3 설정 전체와 새 K5 계약을 구분한다.** `K3_full_settings_read_only_reference`는 출처 보존용이다. 모델의 과학적 설정은 동일하게 유지하되, K·membership·상태 수·계수 수·결과 경로·진입 조건 등 명시된 구조 필드는 K5에 맞게 새로 구성한다. 숫자 3을 일괄 치환하지 않는다.
2. **Global 재사용을 metadata 확인만으로 완료 처리하지 않는다.** PC에서 best binary, ordered cohort, TRAIN/MONITOR 값·mask·창·key, 모델·seed·scaler·설정·runtime·vendor의 실제 의존성을 검증한다. 원 생성 identity와 K5에서 사용하는 identity를 함께 보존한다. 차이가 난다는 이유만으로 전역 검사를 해제하거나 자동 재학습하지 않는다.
3. **runtime.py의 내용은 그대로 유지한다.** 현재 runtime 파일 SHA가 추론 계보 검증에 사용된다. 별도 K5 shape helper에서 Global156 + 5개 local × 8모델의 48개 형상을 검사한다. K3 runtime 파일을 편집해 검사를 우회하지 않는다.
4. **기술 smoke와 production을 구분한다.** 기술 smoke를 수행하면 seed42·군집0의 32개 경로와 그 비용을 별도 기록한다. smoke용 Global을 production Global 재사용으로 표시하거나 smoke32를 production384 완료에 포함하지 않는다.
5. **TEST 동일성은 개수뿐 아니라 실제 key와 target으로 검사한다.** 새 계약과 DEV 계수를 동결한 뒤 적절한 TEST 진입 단계에서 기존 K3와 exact key/target hash를 대조한다. 153명·같은 target 수만 맞는 것으로 완료 처리하지 않는다.
6. **실패와 완료 상태를 보존한다.** 의존성·shape·비유한값·key/target 불일치가 발생하면 해당 상태와 영향을 받는 비교를 실패/보류로 남긴다. 완료된 다른 상태를 삭제하지 않고 부분 결과를 반환한다. GPU 메모리 부족을 이유로 batch/cap을 자동 변경하지 않는다.
7. **사용자가 선택한 GPU 병행 정책을 유지한다.** 외부 GPU PID나 다른 프로젝트의 사용 여부를 근거로 차단하지 않는다. 같은 EWELD 작업공간의 동시 쓰기 보호는 유지하고 실제 병행 여부·실행시간의 범위를 과장하지 않는다.
8. **실행비용을 분리한다.** 원 Global의 과거 학습비용, 재사용 검증비용, 새 local 학습, 추론·DEV 보정·평가·내보내기 비용을 나누어 기록한다.

이 항목들은 구현의 정확성과 비교 가능성을 확보하기 위한 조건이다. 같은 NOFIT의 반복 실행이나 새로운 사용자 확인을 요구하는 절차가 아니다. 현재 첨부의 실제 소스와 배정으로 실행기 제작을 시작할 수 있다. [E3]

## 8. 실험 우선순위와 일정

1. B/EWELD: K5 실행기 구현·필요한 fixture 검증·설치 및 실행 명령 제공.
2. 사용자 PC: 의존성·Global 재사용 검증 후 고정된 K5 local 실험을 진행하고 결과 반환.
3. VEA 전담: 기존 범위의 실제 결과를 반환; 이번 EWELD 검토가 VEA 완료를 뜻하지 않음.
4. Master: K3/K5 공통 고객 결과와 VEA를 검토하고 외부 검증·토의·답변서에 사용할 문장을 확정.

K3 local216개의 관측 학습 wall 4.863055시간에 5/3을 곱하면 K5 local360개에 대한 단순 계획치는 **약 8.105092시간**이다. 이것은 새 K5의 관측 실행시간이 아니며 추론·보정·평가·검증·내보내기·재시도는 포함하지 않는다. GPU 병행과 군집별 shape에 따라 달라지므로 초기 실제 local 시간으로 예상 종료시간을 갱신한다. 성능이 좋지 않다는 이유로 새 cap/alpha/n0 탐색을 시작하지 않는다.

현재는 **K5 한 가지를 먼저 완료**하고, 다른 군집 알고리즘이나 seed 증가는 결과와 남은 일정에 따라 별도 판단한다. standalone B5 보류는 유지한다. K5가 기존 K3보다 나쁘더라도 유효한 민감도 결과로 남긴다.

제출 목표는 기존대로 12월 11일을 1차, 12월 14일을 2차로 유지한다. 12월 10일 통합 정리와 11일 제출을 우선하며, K5 추가실험 때문에 이미 수용된 결과의 문서화를 지연시키지 않는다. 이번 검토는 제출일 변경이나 자동 제출을 수행하지 않는다.

## 9. 논문 및 답변서 반영 방향

기존 방향인 **KEPCO 주 실험 + 외부 공개자료 검증 절 + 데이터셋 간 종합 토의**를 유지한다. 이번 진단만으로 논문 전체를 동등한 세 데이터셋 benchmark로 다시 구성할 필요는 없다. 외부 결과에 맞춰 주장 강도와 적용 범위를 조정한다.

본문에는 EWELD의 주요 정확도·위험 결과와 MAE/sMAPE 불일치의 핵심 설명을 짧게 넣는다. 보충자료에는 64개 출력, 두 seasonal naive, zero/low-positive/other-positive 기여, 4/149고객 분해, seed·월별 예외를 보존한다. K5가 완료되면 별도 민감도 표로 K3와 비교한다. sMAPE 진단의 16개 Fixed 그림은 보충자료 후보이며 현재 제출용 그림으로 확정한 것은 아니다.

### 영문 문장 후보 — 실제 수정원고 반영 전 초안

> On EWELD, lower absolute forecasting error did not imply lower sMAPE. Exact-zero targets accounted for 21.4151% of the evaluation support under equal customer weighting. For the existing predictions, the zero-target stratum contributed 42.8301 percentage points to each neural output's sMAPE and 1.4245 points to the 24-hour seasonal naive baseline. This difference accounted for 77.94–96.50% of the neural–naive sMAPE gap across the 64 output configurations. For example, TiDE with L2-SP and fixed shrinkage achieved an MAE of 52.6298 kWh compared with 59.7273 kWh for the naive baseline, but its sMAPE was higher (73.1041% versus 28.4894%). The decomposition retained the original evaluation customers, targets, predictions, and metric definition. These post-hoc diagnostics identify a limitation in exact-zero prediction and explain the disagreement between error measures; they do not establish uniform superiority across demand regimes or error metrics.

최종 문장과 배치 위치는 VEA 및 K5 결과와 함께 조정한다. 위 초안을 이미 원고에 반영한 것으로 표시하지 않는다.

## 10. 리뷰 이슈 대응의 갱신 범위

| 이슈 | 현재 상태와 다음 업무 |
|---|---|
| R4.1 비교 학습 방식 | 기존 A4와 EWELD 8모델 비교 수용 유지. 새 baseline 학습을 완료한 것으로 추가하지 않음. 원고·답변서 반영 필요 |
| R4.5 외부 일반화 | EWELD K3에 무학습 진단 설명까지 확보. VEA 실제 결과와 외부 적용 한계를 반영한 문서 작업이 남음 |
| R4.6 군집 의존성 | K5 입력·설계 수용, 실행기 제작 단계. K5 성능 결과는 아직 없음 |
| R4.7 개별 손해와 적용 한계 | 0 구간과 음수 예측, TSMixer Global 동률, 월·seed 예외를 근거로 설명 보강 |
| R4.2/R4.3/R4.4/R4.8/R4.9 및 R3 항목 | 기존 승인·대기 범위 유지. 이번 진단으로 통계 검증이나 미수신 C4를 완료 처리하지 않음 |

Master 진행표는 실제로 검토한 R4.5/R4.6/R4.7과 관련 후속 계획을 갱신한다. 실험 준비, 실행 완료, Master 검토, 원고 반영을 각각 구분한다.

## 11. 증거 목록

- **E1 — Master 무결성/계보 검토:** 패키지 `evidence/INTEGRITY_MASTER_RECHECK.md`, `.json`, `integrity_master_recheck.py`.
- **E2 — Master 수치 검토:** `evidence/NOFIT_MASTER_NUMERIC_REVIEW.md`, `.json` 및 검산 스크립트. 원 K3와 포함 집계표를 직접 대조한 범위.
- **E3 — Master K5 실행 준비 검토:** `evidence/K5_MASTER_READINESS_REVIEW.md`, `.json`.
- **E4 — 입력 검토 패키지:** `inputs/JEET_EWELD_NOFIT_REVIEW_AND_K5_NEXT_PLAN_20261205_V1.zip`. 원 첨부를 이름만 바꿔 보존하며 bytes는 동일하다. 그 안의 `numeric/`, `source_evidence/nofit_selected/`, `k5_design/received/`가 각 주장의 출처다.
- **E5 — 기존 수용 K3 원 결과:** SHA-256 `94bc9e05eec711ecba5ba460e2d9ab22f70df5fce40b463b3787e1a3594ab9fe`; 실행 fingerprint `826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94`. 전체 74MB 원 ZIP은 새 전달 패키지에 중복 포함하지 않았다.
- **W1 — 지표 일반 배경:** AutoGluon 공식 SMAPE 문서 및 소스, https://auto.gluon.ai/stable/_modules/autogluon/timeseries/metrics/point.html#SMAPE (2026-12-05 확인). 공식 설명은 0을 포함하는 sparse/intermittent 시계열에 대한 주의를 제시한다. 논문 인용목록에 자동 추가한 것은 아니다.

## 12. 다음 채팅 전달

다음 B/EWELD 채팅에는 이번 Master 전달 ZIP 한 개를 직접 첨부하고, 별도 TXT 프롬프트 전문을 입력한다. 이 ZIP에는 이번 수신 검토 묶음의 정확한 사본과 실제 소스가 들어 있다. 별도 논문작성 채팅에는 아직 실행되지 않은 K5 결과를 전달하지 않으며, 현재 수용된 K3와 진단의 범위만 사용할 수 있다.
