# EWELD size factor=1 무학습 절제 운영 문서

버전: V1 / 기준일: 2026-12-06 (Asia/Seoul)  
분석 namespace: `eweld/results/nofit_size_factor_v1`  
분석 변형: `size_factor_one`

## 1. 근거와 목적

이 도구는 Master의 `01_MASTER_REVIEW_KO.md`, `MASTER_DECISION_AND_NEXT_SCOPE.json`, `02_PROMPT_EWELD_NOFIT_SIZE_FACTOR_V1.txt`에 따른 단일 후속 분석입니다. 해당 원문·원 계약·계수·기대 계수표·source snapshot은 `eweld/configs/nofit_size_factor_v1/authority`에 포함됩니다.

K3는 주 외부 결과, K5는 이미 관찰한 TEST에 대한 사후 분할·군집 수 민감도로 유지합니다. 각 분할의 학습된 pointwise 예측을 고정하고, 수축식 중 군집 크기 항만 1로 바꾼 효과를 평가합니다. 학습 예산·군집 membership·모델·seed를 다시 선택하는 절차는 포함되지 않습니다.

원래의 8방법 전체를 새 방법으로 대체하는 작업이 아닙니다. 추가 size1 결과는 2개 분할 × 8개 모델 × FullFT/L2-SP의 32계열이며, Global/raw/fixed/공식 Hierarchical은 동일 입력에서 대조하는 기존 참조입니다. Scratch 예측은 이 두 전이 방식의 단일 절제에 필요하지 않습니다.

## 2. 고정 입력과 원 실행 identity

| 항목 | K3 | K5 |
|---|---|---|
| 역할 | 주 외부 결과 | 사후 partition/count 민감도 |
| TRAIN 고객 수 | 156 | 156 |
| TRAIN 군집 크기 | 66 / 48 / 42 | 41 / 41 / 36 / 18 / 20 |
| TEST 고객 수 | 153 | 153 |
| TEST 군집 크기 | 원 frozen membership의 153명 | 40 / 41 / 35 / 17 / 20 |
| run 폴더 | `forecast_k3_8model_v1/runs/main_v1_826ed2c65a037a1f92bd7021` | `forecast_spectral_k5_v1/runs/main_v1_0afc08a3ce69144de1669435` |

위 run 폴더는 저장소 루트의 `eweld/results/` 아래에 있습니다.

```text
K3 execution_fingerprint:
826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94

K5 execution_fingerprint:
0afc08a3ce69144de16694357dc78f89e4d88151c7a84fa4bd129beea39e00bb
```

모델은 DLinear, NLinear, TiDE, TSMixer, iTransformer, PatchTST, NBEATS, NHITS이며 seed는 42, 123, 777입니다. TRAIN 2018–2019, MONITOR 2020 상반기, DEV 2020 하반기, TEST 2021 및 input 504h / horizon 24h / origin stride 24h를 유지합니다.

원 실행 계약·source manifest·source 파일·authority metadata·calibration·공식 평가표·완료 audit를 확인합니다. 실제 TEST Global/raw NPZ는 모델·seed·군집에 맞게 읽습니다. source snapshot은 근거를 확인하는 데 사용하며 기존 학습 모듈을 실행하지 않습니다. 원 학습 checkpoint와 전체 hourly/preparation cache를 재감사하는 절차도 요구하지 않습니다.

기존 원본 `CUSTOMER_MONTH_SEED.csv` 대용량 파일은 필수 입력이 아닙니다. 원 customer/seed 공식 점수와 연간·군집·월별 요약을 고정 예측에서 재구성하여 대조합니다. 이미 Master가 회수한 월별 평균표를 다시 만들기 위해 원 GPU 실험을 실행하지 않습니다.

## 3. 계산식과 정밀도

공식식:

```text
size_factor = n / (n + 75)
lambda_H = round_grid(lambda_fixed × f_seed × size_factor × stability_factor)
```

추가식:

```text
lambda_size1 = round_grid(lambda_fixed × f_seed × 1 × stability_factor)
yhat_size1 = yhat_Global + lambda_size1 × (yhat_local_raw − yhat_Global)
```

FullFT에는 FullFT raw, L2-SP에는 L2-SP raw를 사용합니다. 이미 혼합된 fixed/Hierarchical 예측을 raw 입력처럼 다시 혼합하지 않습니다. 각 고객에게 frozen membership의 해당 cluster 계수 하나를 적용하고, 모델·seed·run lineage도 맞춥니다.

원 fixed λ, seed별 DEV gain, finite-gain 처리, f_seed, stability, 0.10 안정화 항, clamp, 0.05 grid와 Python nearest ties-to-even을 유지합니다. 원본 `n0=75` 기록은 보존하고 신규 분석에 `effective_size_factor=1`만 선언합니다. 0으로 남는 계수에는 원식의 이유를 기록합니다. TSMixer의 λ=0은 완료된 학습 이후의 DEV 계수 결과이며 다른 데이터셋의 구조적 fallback 정책을 적용하지 않습니다.

Master의 기대 계수표는 K3 48셀 중 44셀, K5 80셀 중 78셀이 바뀌는 것으로 기록합니다. 이 선검토 결과는 새 성능 결과가 아닙니다. 원 계수 재구성이 다르면 rounding/precision/source identity를 점검하며 원 저장 계수나 공식 metric을 수정하지 않습니다.

## 4. 설치와 실행 명령

### 기본 명령

패키지 디렉터리에 `00_INSTALL_AND_CHECK.ps1`이 있는 상태에서 실행합니다.

```powershell
Set-Location 'D:\tmp\JEET_R1_EWELD_SIZE_FACTOR_ABLATION_NOFIT_TOOLS_V1'
.\00_INSTALL_AND_CHECK.ps1
.\02_RUN.ps1
```

위 두 명령은 순서대로 실행합니다. 첫 명령이 실패하면 Run으로 진행하지 않고 출력된 구체적인 실패 원인을 확인합니다. 설치기 자체가 Run을 자동으로 시작하지 않습니다.

| 파일/Action | 역할 | 실데이터 신규 점수 계산 |
|---|---|---|
| `00_INSTALL.ps1` | add-only 설치 및 manifest/native parser 검증 | 없음 |
| `00_INSTALL_AND_CHECK.ps1` | 설치 성공 후 Check | 없음 |
| `01_CHECK.ps1` / `Check` | 환경·원 입력 metadata·128계수·소형 수치 probe | 없음 |
| `02_RUN.ps1` / `Run` | 저장 NPZ 정합성 검증·재혼합·점수·집계·audit | 있음 |
| `03_RESUME.ps1` / `Resume` | 검증된 단위를 재사용하고 분석 이어가기 | 미완료 분석 단위 |
| `04_COLLECT.ps1` / `Collect` | 기존 성과·실패 기록을 반환 ZIP으로 수집 | 없음 |
| `05_PACK_TRANSFER.ps1` / `PackTransfer` | 다른 PC용 분석 재개 bundle | 없음 |
| `06_RESTORE_TRANSFER.ps1` | manifest 검증 후 add-only 복원 | 없음 |

설치된 단일 진입점도 동일합니다.

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\SIZE_FACTOR_NOFIT.ps1 -Action Check
.\eweld\scripts\SIZE_FACTOR_NOFIT.ps1 -Action Run
.\eweld\scripts\SIZE_FACTOR_NOFIT.ps1 -Action Resume
.\eweld\scripts\SIZE_FACTOR_NOFIT.ps1 -Action Collect
.\eweld\scripts\SIZE_FACTOR_NOFIT.ps1 -Action PackTransfer -Destination 'E:\JEET_TRANSFER'
```

이 명령들을 한 번에 모두 실행할 필요는 없습니다. 최초에는 Check와 Run, 중단 후에는 Resume, 결과 ZIP만 다시 필요하면 Collect, PC 이동이 필요하면 PackTransfer를 선택합니다.

### 다른 Root 또는 Python

```powershell
.\01_CHECK.ps1 -Root 'E:\jeet_eweld'
.\02_RUN.ps1 -Root 'E:\jeet_eweld'
```

환경 경로도 다른 경우:

```powershell
.\01_CHECK.ps1 -Root 'E:\jeet_eweld' -Python 'E:\envs\eweld310\Scripts\python.exe'
.\03_RESUME.ps1 -Root 'E:\jeet_eweld' -Python 'E:\envs\eweld310\Scripts\python.exe'
```

Python 3.10, NumPy 1.26.4, pandas 2.2.3을 검증하며 도구가 자동 설치·업그레이드하지 않습니다. 원 모델 GPU framework를 import하는 환경 probe도 요구하지 않습니다.

## 5. Check와 Run의 검증 범위 차이

`Check`는 원 contracts/source/identity/calibration/공식 표의 수용 상태와 필요한 예측 파일 존재를 검사합니다. 128개 계수를 재구성하고 작은 인공 배열로 혼합 방향, 0 target sMAPE, 원 hierarchy와 size 제거, target 불일치 거부를 검사합니다. 새 분석의 계약·계수표·CHECK_REPORT를 별도 결과 namespace에 기록합니다.

`CHECK PASS`는 실제 153명 TEST 배열 전체의 검증 완료를 뜻하지 않습니다. `CHECK_REPORT.json`의 `pointwise_array_hashes_fully_checked`는 false이며 `production_analysis_executed`도 false입니다. `Run`/`Resume`에서 읽는 NPZ별 SHA256, 고객·origin·horizon·target·seed·model·run identity와 원 source metadata를 검증합니다. 고객 수만 153명으로 같다는 조건으로 교체된 고객이나 다른 target을 허용하지 않습니다.

같은 원 NPZ에 원 공식 계수를 적용한 점수도 계산합니다. 원 customer/seed 공식 score와 연간·군집·월별 집계를 재현하지 못하면 새 결과를 완료로 수용하지 않습니다. 저장된 최종 점수를 새 size1 점수로 임의 복사하거나 요약 MAE들을 선형 혼합하지 않습니다.

현재 빌드 환경의 소형 기술 검증·정적 검사는 사용자 Windows 환경의 실데이터 실행과 구분합니다. Windows PowerShell이 없는 빌드 환경에서 native 실행 PASS를 주장하지 않습니다. 사용자 PC에서는 설치 전에 실제 native parser가 실행됩니다.

## 6. 실행 단위와 재개

전체 분석 단위는 K3/K5 × 8모델 × 3seed의 **48개**입니다. 단위 하나에서 153명과 해당 membership을 따라 FullFT/L2-SP를 처리합니다. 단위가 원 입력·support·공식 점수 검사를 통과한 뒤 완료 기록과 해시를 남깁니다.

`Run`을 재실행해도 검증된 동일 단위를 재사용합니다. `Resume`는 중단 이후 이어가기 의도를 명확히 하는 진입점입니다. 실행 fingerprint에는 원 입력 identity, 새 분석 source identity, 계수 identity, 수치 환경 및 범위가 포함됩니다. 경로가 다른 PC로 바뀌어도 동일 상대 경로와 내용으로 검증할 수 있게 기록합니다. 다른 코드·입력 identity를 동일 완료 상태로 강제 취급하지 않습니다.

중간 실패가 발생하면 이미 완료된 단위를 보존하며 실패 단위·traceback·시각을 기록합니다. `Run`/`Resume`는 결과 수집을 시도하므로 전체 완료 전에도 반환 ZIP을 검토할 수 있습니다. 강제 종료·전원 중단으로 자동 수집이 수행되지 못한 경우 다시 `Collect` 또는 `Resume`를 실행합니다.

동일 분석 결과 namespace에는 writer lock을 사용합니다. GPU lock이 아니라 **같은 분석 결과를 동시에 쓰는 작업을 막는 파일 잠금**입니다. 파일이 남아 있다는 사실만으로 작업이 살아 있다는 뜻은 아니며 프로세스 종료 시 OS 잠금이 해제됩니다. 잠금 오류가 나면 해당 결과를 쓰는 다른 분석 명령이 끝난 뒤 다시 실행합니다. VEA 등 다른 프로젝트의 GPU 사용량·PID는 검사하지 않습니다.

## 7. 결과 폴더와 완료 판정

| 위치/파일 | 의미 |
|---|---|
| `nofit_size_factor_v1/LATEST.json` | 현재 분석 run의 상대 경로와 fingerprint |
| `runs/size1_<fingerprint 앞 24자리>/ANALYSIS_CONTRACT.json` | 원 run identity, 고정 범위, 계산·해석 계약 |
| `INPUT_IDENTITIES.json` | 읽은 원 metadata·근거의 identity |
| `SOURCE_MANIFEST.json` | 이번 도구 source identity |
| `COEFFICIENTS128.csv` | 공식 계수, 각 factor, size1 계수, 변경 여부와 0 이유 |
| `CHECK_REPORT.json` | metadata/계수/소형 수치 검사 범위와 결과 |
| `RUN_STATUS.json` | 분석 완료/부분 상태, 완료 단위 수, 평가·audit 상대 경로 |
| `units/` | 단위별 attempt·완료 증거와 재개용 중간 결과 |
| `invocations/` | 각 실행 요청·실패·종료·audit 기록 |
| `evaluations/<실행 식별자>/` | 실제 통합 결과 표와 EVALUATION/SUPPORT_AUDIT/MANIFEST |
| `EVALUATION_CURRENT.json` | 최신 평가 결과 상대 경로와 manifest 해시 |
| `returns/` | Master 검토용 결과 ZIP |
| `commands/<명령 식별자>/CONSOLE.txt` | Python 명령 로그와 실패/종료 기록 |
| `transfers/` | 별도 Destination을 지정하지 않았을 때의 PC 이전 ZIP |

정상 완료 판정에서는 다음을 함께 확인합니다.

1. `RUN_STATUS.json`: `status=COMPLETE`, `completed_units=48`, `expected_units=48`.
2. 해당 실행의 `EXECUTION_AUDIT.json`: `status=PASS`, 원 공식 점수 재구성 통과.
3. `EVALUATION.json`: 요약 32개 상태가 모두 COMPLETE이고 필수 행 수가 기대값과 일치.
4. 반환 ZIP manifest의 파일 무결성 및 누락 여부.

`Check`만 수행한 상태, `Collect`가 ZIP을 만들었다는 상태, 런처가 정상 종료했다는 상태를 실데이터 평가 완료와 동일하게 보지 않습니다. 런처는 Python 종료 코드를 보존하고 자신의 JSON/ZIP은 진단 증거로만 기록합니다. 원 비정상 종료가 나중의 수집 성공으로 가려지지 않게 합니다.

## 8. 산출표 이름과 크기

아래는 모든 예정 분석이 완료되었을 때의 행 수입니다. PARTIAL에서는 일부 표가 미완료 상태 또는 부분 행을 포함할 수 있으므로 상태·실제 행 수·실패 기록을 함께 봅니다.

| 파일 | 완료 시 기대 행 수 | 내용 |
|---|---:|---|
| `COEFFICIENTS128.csv` | 128 | K3 48셀 + K5 80셀, 계수와 factor |
| `SIZE1_SUMMARY32.csv` | 32 | 분할·모델·전이 방식의 전체 정확도/위험 |
| `SIZE1_SEED_SUMMARY96.csv` | 96 | 동일 범위의 seed별 지표 |
| `CUSTOMER.csv.gz` | 4,896 | 고객별 3seed 지표 평균 |
| `CUSTOMER_SEED.csv.gz` | 14,688 | 고객·seed 지표 |
| `CLUSTER_SUMMARY128.csv` | 128 | 해당 partition 군집별 결과 |
| `MONTH_SUMMARY384.csv` | 384 | 32계열 × 12개월 |
| `CUSTOMER_MONTH.csv.gz` | 54,432 | 유효 월별 support의 고객·월 지표 |
| `CUSTOMER_MONTH_SEED.csv.gz` | 163,296 | 고객·월·seed 지표 |
| `CONTRASTS64.csv` | 64 | 공식-H→size1 및 Fixed→size1 비교 |
| `MONTHLY_CONTRASTS768.csv` | 768 | 위 비교의 월별 결과 |
| `SEVERE_CUSTOMERS.csv.gz` | 사례 수에 따라 변동 | 연간 severe 사례 |
| `MONTHLY_SEVERE_CASES.csv.gz` | 사례 수에 따라 변동 | 3seed 지표 평균의 고객·월 severe |
| `SEED_MONTH_SEVERE_CASES.csv.gz` | 사례 수에 따라 변동 | 개별 seed·월 severe |
| `ACTIVATION.csv` | 계열별 기록 | λ=0/양수, 활성 고객, tie/위험 범위 |

severe 사례는 size1/공식-H/fixed 중 어느 하나라도 조건에 해당하는 합집합을 기록합니다. 유리한 사례만 고르거나 임의 top-N 제한으로 잔여 손해를 숨기지 않습니다. gzip CSV는 큰 필수 표를 보존하기 위한 압축 방식입니다. ZIP 안에서 파일을 한 번 꺼낸 뒤 gzip 해제 가능한 도구로 CSV를 열 수 있습니다. 이를 보기 위해 분석을 다시 실행할 필요는 없습니다.

## 9. 지표 해석

MAE와 RMSE는 kWh, sMAPE는 %입니다. 고객별로 각 seed의 지표를 계산한 다음 3seed 지표를 평균하고, 전체 결과는 고객 동일 가중으로 집계합니다. 여러 seed의 예측을 먼저 평균한 ensemble 지표로 바꾸지 않습니다.

Global 대비 gain의 부호는 개선일 때 양수입니다. `negative gain < 0`, `severe gain <= -5%` 기준을 유지합니다. **평균 고객 gain**은 고객별 상대 gain의 평균이며, **전체 MAE 감소율**은 전체 평균 MAE 간 비율이므로 두 숫자가 같지 않을 수 있습니다.

전체 153명 기준 위험과 λ>0인 활성 고객 집단의 위험을 구분합니다. λ=0이면 예측이 Global과 같을 수 있으며, 해당 고객을 개선 사례나 학습 fallback으로 바꾸어 표시하지 않습니다. TSMixer도 같은 규칙을 적용합니다.

Global MAE가 매우 작을 때 상대 gain이 커질 수 있으므로 절대 MAE 차이를 함께 봅니다. 이 분석은 정의를 바꾸기 위한 epsilon 추가, 0 target 제외, prediction clipping, 비교 고객 선별을 하지 않습니다. 비교표에서 `method_minus_global` 또는 `size1_minus_baseline` 형식의 절대 차이는 양수일 때 오차 증가를 뜻하므로 해당 열 이름을 함께 확인하십시오.

월별 분모는 frozen 원점 지원을 따릅니다.

| 월 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 고객 수 | 153 | 153 | 152 | 151 | 149 | 145 | 141 | 137 | 135 | 133 | 126 | 126 |

연간 severe 0은 개별 seed와 모든 월의 severe 0을 뜻하지 않습니다. 월별 사례 조합 수에는 같은 고객의 모델·월 반복이 들어가므로 독립 고객 수나 새로운 통계적 유의성으로 해석하지 않습니다. 이번 범위에는 새 CI/p-value가 없습니다.

## 10. 문제 발생 시 처리

| 표시/상황 | 다음 조치 |
|---|---|
| 설치 기존 파일 충돌 | 출력된 충돌 경로와 설치 증거 ZIP을 확인합니다. 기존 파일을 삭제·강제 덮어쓰지 말고 동일 버전인지 검토합니다. |
| Python/NumPy/pandas 버전 불일치 | 원 EWELD 전용 Python 경로를 확인하거나 `-Python`을 지정합니다. 도구가 환경을 업그레이드하지 않습니다. |
| 원 source/contract/audit identity 불일치 | 해당 원 경로가 수용된 production run인지 확인합니다. 검증 값을 임의로 수정하지 않습니다. |
| 필수 NPZ/metadata 없음 | 명시된 원 파일을 백업/PackTransfer에서 복원합니다. compact 결과 ZIP에 배열이 없으면 그것만으로 재혼합할 수 없습니다. |
| NPZ·target·support·공식 점수 불일치 | 해당 결과 ZIP을 전달하여 원인 검토를 받습니다. 고객을 줄이거나 공식 점수를 새 값으로 맞추지 않습니다. |
| 파일 접근 거부·sharing violation | 파일 점검/동기화/압축 프로그램이 해당 파일을 잡고 있는지 확인합니다. 도구의 제한된 재시도 후에도 막히면 그 작업이 끝난 뒤 Resume합니다. 권한 전체 변경을 전제로 하지 않습니다. |
| 같은 분석 writer lock 충돌 | 해당 namespace의 다른 분석/수집/이전 작업을 먼저 완료한 뒤 실행합니다. |
| PARTIAL/종료코드 2 | 반환 ZIP과 실패 단위를 확인하고 같은 도구의 `03_RESUME.ps1`을 실행합니다. 원 GPU 학습 Resume가 아닙니다. |
| 강제 종료/PC 재시작 | 완료 단위는 보존됩니다. `03_RESUME.ps1`으로 검증 후 이어갑니다. |
| 결과 ZIP 수집 실패 | 원 실패 로그와 진단 ZIP을 보존하고, 파일 접근/저장 공간을 확인한 뒤 `04_COLLECT.ps1`을 실행합니다. |

Run/Resume는 원본을 읽기 전용으로 사용하지만, 동시에 원 K3/K5 결과를 변경하는 프로그램과의 정합성을 보장하는 방식은 원 identity 검사입니다. VEA GPU 작업 여부를 검사해 차단하지 않으며 원본 identity가 달라지면 분석 입력 변경으로 보고합니다.

## 11. 다른 PC로 이동하기

현재 PC에서:

```powershell
Set-Location 'D:\tmp\JEET_R1_EWELD_SIZE_FACTOR_ABLATION_NOFIT_TOOLS_V1'
.\05_PACK_TRANSFER.ps1 -Destination 'E:\JEET_TRANSFER'
```

이전 ZIP 이름은 `JEET_R1_EWELD_SIZE_FACTOR_NOFIT_TRANSFER_<UTC>_<uuid8>.zip`입니다. 기본 위치는 새 namespace의 `transfers`이며 `-Destination`을 지정하면 그 폴더에 저장합니다. `.zip.sha256`과 `.receipt.json`도 기록합니다.

PackTransfer는 원 metadata, 필요한 TEST prediction NPZ, 분석 완료 단위, 신규 code/config/launcher 및 검증에 필요한 원 source/config identity를 이전합니다. 전체 원 학습 cache와 checkpoint는 포함하지 않으므로 **이번 CPU 무학습 분석 재개용**입니다. 전용 Python 환경은 목적 PC에 따로 있어야 합니다.

새 PC에서:

```powershell
Set-Location 'D:\tmp\JEET_R1_EWELD_SIZE_FACTOR_ABLATION_NOFIT_TOOLS_V1'
.\06_RESTORE_TRANSFER.ps1 -Archive 'E:\JEET_TRANSFER\실제_이전파일명.zip' -Root 'D:\jeet_eweld'
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\SIZE_FACTOR_NOFIT.ps1 -Action Check
.\eweld\scripts\SIZE_FACTOR_NOFIT.ps1 -Action Resume
```

독립 복원 스크립트는 이전 ZIP의 `TRANSFER_MANIFEST.json` schema `JEET_EWELD_SIZE1_TRANSFER_V1`, `analysis_only=true`, 파일 entry 집합·크기·SHA256을 확인합니다. ZIP64와 스트리밍 해시를 사용하므로 예측 배열 전체를 메모리에 올려 검증하지 않습니다. 모든 기존 대상 파일의 충돌도 먼저 검사하고, 동일 분석 writer lock을 잡은 뒤 변경 여부를 다시 확인합니다. 동일 파일은 재사용하고 새 파일만 추가합니다.

허용된 범위는 신규 분석 code/config/docs/launcher/results, 지정된 K3/K5 run의 분석 의존 파일, 원 source identity 검증용 code·제한된 config metadata입니다. 원 코드의 비-Python 예외는 두 forecast 모듈 각각의 `vendor/jeet_original/config/stage07_adaptive_global.json`과 `stage08_adaptation_shrinkage.json`, 정확히 4개만 허용합니다. 그 외 임의 JSON을 원 code 경로에 추가해 복원하지 않습니다. raw inputs, 가상환경, Git, checkpoint, 잠금 파일 및 결과 ZIP의 재귀 포함은 제외합니다. 경로 탈출이나 허용 범위 밖의 ZIP entry도 거부합니다.

목적지에 다른 내용의 파일이 있으면 복사를 시작하기 전에 실패합니다. 다른 실험 결과가 존재하는 루트에 무조건 덮어쓰기 복원하지 않습니다. 이전에 완료한 복원 파일이 동일하면 재실행 때 재사용할 수 있습니다. 복원 성공은 원 학습 환경이나 전체 학습 재개 상태까지 복원했다는 뜻이 아닙니다.

## 12. Master 전달과 해석 제한

Master 검토에는 Python `RETURN ZIP`이 가리키는 최신 분석 결과 ZIP을 전달합니다. 반환 파일명은 `JEET_R1_EWELD_SIZE_FACTOR_NOFIT_RESULT_<UTC>_<runfp10>.zip`이며 `returns`에 저장됩니다. 같은 이름의 `.zip.sha256`과 `.receipt.json`을 보관합니다. ZIP 루트의 `RESULT_STATUS.json`에서 수집 상태와 원 분석 완료 상태를 확인하고, `MANIFEST.json`으로 포함 파일의 해시를 확인합니다. 선택한 신규 run·현재 명령 로그·코드·authority는 ZIP의 `payload/eweld/...` 아래에 들어갑니다. 필수 표에 텍스트 크기 상한을 적용하여 조용히 생략하지 않습니다. launcher ZIP은 프로그램 시작/종료·권한·parser 문제를 진단하는 자료이고, 분석 표·audit를 포함한 반환 ZIP의 대체물이 아닙니다. PackTransfer ZIP은 배열을 포함하는 PC 이동용이므로 일반적인 Master 수치 검토에는 반환 ZIP을 우선 사용합니다.

도구는 개선·악화 여부와 무관하게 고정된 32계열 전체를 보고합니다. 각 K 내부에서 size 항 제거의 효과는 비교할 수 있으나 K3→K5의 전체 차이는 membership·local 학습·DEV 근거도 달라진 결과이므로 단일 size 항의 순수 효과로 단정하지 않습니다. n0=75가 최적임을 입증하거나 새로운 n0 선택을 완료한 것으로 표현하지 않습니다.

K3 주 결과와 K5 사후 민감도를 보존하고 size1을 추가 보충 분석으로 제출합니다. 새 independent holdout, 선택 전 확증 실험 또는 새 주방법으로 부르지 않습니다. 기존 B5 max_steps 보류, VEA S600 별도 범위 및 다른 리뷰 이슈의 완료 상태도 이번 결과만으로 변경하지 않습니다.

GPU fit/forward 비용은 추가 0이지만 CPU I/O·혼합·평가·검증·압축 비용은 실제로 발생합니다. 동시 VEA 작업이 있으면 경과 시간은 해당 PC의 실제 공유 자원 상황을 포함합니다. 종료 시각을 사전 몇 분으로 보장하지 않습니다. Master 일정은 2026-12-09 주요 계산, 12-10 통합, 12-11 1차 제출, 12-14 예비 제출이며 이번 패키지가 원고 제출을 직접 수행하지 않습니다.
