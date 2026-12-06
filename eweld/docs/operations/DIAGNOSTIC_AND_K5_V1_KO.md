# EWELD sMAPE 무학습 진단과 K5 후속 계획 — V1

## 먼저 실행할 작업

**현재 완료된 K3의 저장 예측을 이용해 sMAPE 차이를 진단합니다. 다음 단계인 Spectral K5는 별도 명령으로 계획과 필수 입력을 수집합니다.**

이번 사용자 지시의 순서에 따라 A는 실행 도구로 완성했고, B는 후속 실행기를 만들기 위한 구체적인 계획·저장 배정 확인·현재 소스 수집 도구로 제공합니다. B의 학습·재개·평가 실행기를 이번 파일에 구현했다고 표시하지 않습니다. K5 학습은 어느 명령에서도 자동으로 시작되지 않습니다.

현재 완료 K3는 Master가 수용한 `8모델 × 3seed`, 240학습·240 DEV·240 TEST·48보정 셀·64출력 결과입니다. 이번 진단은 그 결과를 설명하는 추가 분석이며, 0·음수·고객·불리한 seed를 제거하거나 sMAPE 정의를 바꾸지 않습니다. 실제 불일치가 발견되면 그 범위를 기록합니다.

## 1. 압축 해제와 한 번에 실행

ZIP을 `D:\tmp`에 풀어 다음 파일이 보이게 하십시오.

`D:\tmp\JEET_R1_EWELD_DIAGNOSTIC_AND_K5_SUPPLEMENT_TOOLS_V1\00_INSTALL_AND_RUN.ps1`

Windows PowerShell에서 실행합니다. Python 명령을 직접 입력할 필요가 없습니다.

```powershell
Set-Location 'D:\tmp\JEET_R1_EWELD_DIAGNOSTIC_AND_K5_SUPPLEMENT_TOOLS_V1'
.\00_INSTALL_AND_RUN.ps1
```

순서는 **새 도구 설치 → 설치된 작은 fixture SelfTest → 실제 NOFIT 진단**입니다. SelfTest가 실패하면 실제 배열 진단을 시작하지 않습니다. 설치 전 Windows의 네이티브 PowerShell parser가 스크립트를 확인합니다.

현재 경로는 아래대로 사용합니다.

| 항목 | 경로 |
|---|---|
| EWELD 작업 루트 | `D:\jeet_eweld` |
| 기존 전용 Python | `D:\jeet_eweld\eweld\.venv_paper310\Scripts\python.exe` |
| 읽을 K3 run | `eweld\results\forecast_k3_8model_v1\runs\main_v1_826ed2c65a037a1f92bd7021` |
| 새 진단 코드 | `eweld\code\jeet_diagnostic_v1` |
| 새 진단 설정·Master 근거 | `eweld\configs\diagnostic_k5_v1` |
| 새 진단 결과 | `eweld\results\nofit_diagnostic_v1` |
| K5 계획 결과 | `eweld\results\k5_supplement_plan_v1` |

기존 입력 폴더나 작업 루트를 이동하지 않습니다. 설치는 새 경로 추가만 수행하고, 내용이 같은 파일은 재사용합니다. 같은 설치 대상에 다른 파일이 있으면 그 파일을 보존하고 충돌 경로를 보고합니다. Git 저장·push, 패키지 설치, 기존 K3 모듈 덮어쓰기는 포함하지 않습니다.

## 2. 따로 실행하거나 다시 이어가기

이미 설치했다면 다음 명령만 사용하면 됩니다.

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\17_NOFIT_DIAGNOSTIC.ps1 -Action Run
```

중간에 창이 닫히거나 읽기 오류가 발생한 경우:

```powershell
.\eweld\scripts\17_NOFIT_DIAGNOSTIC.ps1 -Action Resume
```

업체별 완료 진단의 코드·설정 identity, 결과 파일 SHA, 소비한 원 cache·prediction SHA를 확인한 후 완료 업체를 재사용합니다. 불완전 업체를 제외하고 평균을 계산하지 않습니다. 파일 점검 프로그램이 잠시 접근을 막으면 제한된 횟수만 재시도하며, 계속 실패하면 원 파일과 증거를 보존합니다.

다른 명령은 아래와 같습니다.

| 명령 | 실제 작업 |
|---|---|
| `-Action Inspect` | 승인된 K3 텍스트 기록·manifest를 검증하고 필요한 배열의 존재 여부를 확인합니다. 배열을 읽어 지표를 계산하지 않으며 이전 진단 완료 이력을 덮어쓰지 않습니다. |
| `-Action SelfTest` | 임시 모의 자료로 수치·읽기·재개·설치된 진단 테스트를 실행합니다. 실제 실험의 완료를 뜻하지 않습니다. |
| `-Action Run` | 원 배열을 읽고 진단하며 검증된 완료 진단은 재사용합니다. |
| `-Action Resume` | Run과 같은 완료 검증을 적용해 이어갑니다. |
| `-Action Status` | 현재 코드·설정 identity의 진단 상태를 읽고 완료 결과의 저장 해시를 확인합니다. |
| `-Action Collect` | 기존 진단 결과만 ZIP으로 다시 취합합니다. 완료로 표시할 경우 선택 snapshot의 audit·출력 해시를 확인하며 모델을 실행하지 않습니다. |

기본 chunk는 업체 한 곳의 32개 일별 origin입니다. 고객별 NPZ 파일 하나씩 읽으며 전체 고객의 예측 배열을 메모리에 모으지 않습니다. 필요할 때만 `-ChunkOrigins 16`처럼 바꿀 수 있습니다. 이는 자원 사용 단위이며 실험 고객·창·계수를 바꾸는 옵션이 아닙니다.

## 3. sMAPE 진단에서 하는 일

### 고정된 지표와 대상

sMAPE는 기존 코드와 같은 `200 * abs(y-p) / (abs(y)+abs(p))`이며 분모가 정확히 0이면 0입니다. clipping, epsilon 대체, 0 근처의 값 재분류를 추가하지 않습니다.

원 TEST 대상은 153개 고객, 51,360개 일별 origin, seed당 1,232,640개 target입니다. 각 raw prediction의 파일 SHA, 고객·시각·24h target 값, job·best-state 계보, 역할·단위를 승인된 기록과 연결합니다. 이후 64개 신경망 출력과 24h/168h naive를 같은 키에서 계산합니다. 기준선은 기존 표 형식에 맞춰 모델별로 반복 기록하므로 결과 요약은 64+16=80행입니다. 기준선 16행을 서로 독립적인 16개 모델로 해석하지 않습니다.

Fixed/Hierarchical은 새 모델 예측이 아니라 **기존 DEV 계수와 저장된 Global/local 예측을 동일 산식 `g + λ*(a-g)`로 조합**한 것입니다. 계수 재보정은 하지 않습니다.

### TRAIN에서 정한 구간

target을 정확한 0, 음수, 작은 양수, 그 외 양수로 나눕니다. 작은 양수는 **각 고객 released TRAIN 2018–2019 양수값의 linear P10 이하**입니다. TRAIN 양수가 없다면 threshold는 null이고 작은 양수는 N/A입니다. 이 경우 TEST의 양수 target은 그 외 양수에 남깁니다. TEST 값으로 임계값을 만들지 않습니다.

이 네 구간에 예측의 음수·0·양수 부호를 교차해 12개 bin을 만듭니다. 각 bin 오차합을 원 고객·seed의 전체 target 수로 나누고, 세 seed 지표를 동일 가중한 뒤 153개 고객을 동일 가중합니다. 구간 내 평균은 별도 설명용 열입니다. MAE·sMAPE 기여합이 원 전체 지표로 돌아오는지 검산하며 RMSE의 구간별 제곱근을 더하지 않습니다.

### 별도 확인

- 24h naive 오차가 0인 U89/U117/U121/U209는 실제 target을 읽어 ALL_ZERO, CONSTANT_NONZERO, VARYING으로 분류합니다. 0오차만 보고 0 target이라고 추측하지 않습니다.
- TSMixer의 Global/Fixed/Hierarchical 실제 배열 동일성, λ, 전이 parameter numel 비율과 학습 완료를 연결해 기록합니다. 부분 전이가 성능 저하의 유일 원인이라고 단정하지 않습니다.
- 기존 월별·seed별·군집별 요약을 그대로 복사해 검토에 붙입니다. 이들을 새 전체 재감사 조건으로 만들지 않습니다.

## 4. 성공 표시와 반환할 ZIP

실제 배열 진단이 완료되면 다음이 표시됩니다.

```text
NOFIT DIAGNOSTIC COMPLETE | 153 customers x 3 seeds | fit=0 predict=0
RETURN ZIP ...JEET_EWELD_NOFIT_DIAGNOSTIC_RESULT_....zip
... status=DIAGNOSTIC_COMPLETE
EWELD diagnostic launcher exit code: 0
```

반환 ZIP 위치:

`D:\jeet_eweld\eweld\results\nofit_diagnostic_v1\returns\JEET_EWELD_NOFIT_DIAGNOSTIC_RESULT_*.zip`

**이번에는 이 NOFIT 결과 ZIP을 올려주시면 됩니다.** 실행 도구 ZIP과 실행 결과 ZIP을 구분하십시오. launcher evidence만 올리면 진단 표가 없어 검토가 제한될 수 있습니다.

주요 결과는 run 아래 `snapshots\<시각>\`에 있습니다.

| 파일 | 검토할 내용 |
|---|---|
| `DIAGNOSTIC_REPORT_KO.md` | 실제 진단 결과·해석 범위·다음 순서 |
| `SMAPE_MAE_CONTRIBUTION.csv` | 모델·출력별 12구간의 전체 지표 기여와 구간 내 평균 |
| `TARGET_BIN_GAP_VS_NAIVE.csv` | 0·음수·작은 양수·기타 양수가 naive 대비 차이에 기여한 정도 |
| `DIAGNOSTIC_TARGET_PREDICTION_BINS.csv` | 고객·seed·모델·출력별 440,640개 교차 구간 행 |
| `METRIC_RECONCILIATION.csv` | 기존 80요약과 MAE·RMSE·sMAPE 검산 |
| `CUSTOMER_SEED_METRIC_RECONCILIATION.csv` | 36,720개 고객·seed·출력 단위 검산 |
| `TRAIN_P10_THRESHOLDS.csv` | 임계값·TRAIN 양수/0/음수·released 수 |
| `NAIVE_PERFECT_CUSTOMER_FACTS.csv` | 네 업체의 실제 TEST target 사실 |
| `TSMIXER_TRANSFER_AND_SHRINKAGE.csv` | 18개 전이 상태의 numel·λ·배열 동일성 |
| `SOURCE_MONTH_SUMMARY.csv`, `SOURCE_SEED_SUMMARY.csv`, `SOURCE_CLUSTER_SUMMARY.csv` | 기존 평가표 원본 재사용 |
| `DIAGNOSTIC_AUDIT.json` | 이번 진단의 키·지표 검산과 파일 해시; 모델 전체 과학적 재감사를 뜻하지 않음 |

결과 ZIP에는 진단 CSV·JSON·문서, 고객별 재개 증거, export 직전까지의 명령·콘솔 기록과 manifest가 포함됩니다. 원 target/prediction NPZ, checkpoint, 원자료, 가상환경은 포함하지 않습니다. 최종 export receipt와 launcher 종료 기록은 PC에 별도로 남습니다. 저장 해시 검증과 과학적 완료는 구분해 표시합니다.

`INPUTS_MISSING`, `DIAGNOSTIC_PARTIAL`, `DIAGNOSTIC_FAILED`, exit 2는 완료가 아닙니다. 정확한 누락·불일치 경로와 실패 증거가 결과 ZIP에 남습니다. 임의로 해당 고객을 빼거나 자동 재학습하지 않습니다.

## 5. 다음 K5 계획 실행

NOFIT와 별도로 다음 명령을 실행하면 됩니다. 진단이 먼저이며, 계획 수집 자체는 학습을 시작하지 않습니다.

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\18_K5_SUPPLEMENT_PLAN.ps1 -Action Plan
```

반환 위치:

`D:\jeet_eweld\eweld\results\k5_supplement_plan_v1\returns\JEET_EWELD_K5_SUPPLEMENT_PLAN_RESULT_*.zip`

이 ZIP에는 저장 Spectral K5 seed42 배정의 출처, 현재 실제 공통·학습 소스, Global 재사용 후보 24개, 고정 계약·계산량·빠진 입력을 모읍니다. 실제 배정 CSV가 없거나 provenance가 맞지 않으면 없는 자료를 정확히 기록합니다. 이를 NOFIT의 실패나 K3 수용 취소로 해석하지 않습니다.

K5는 156고객의 기존 **41/41/36/18/20** 배정을 사용합니다. 최소 20은 경고이며 18명 군집을 자동 제외하지 않습니다. 기존 Global 24개를 호환성 확인 후 재사용할 경우 **새 Local 360 fit**이 필요합니다. 총 상태 차이인 144개만 학습하는 계획이 아닙니다. 보정 80셀·요약 64행·seed 192행·군집 320행을 계획합니다.

현재 K3 모델별 cap/α/lr/batch/scaler/sampling/scheduler/early stopping/best 정책을 유지합니다. K5 local은 모두 새로 학습하고, 자체 DEV 예측으로 λ를 보정합니다. 기존 K3 local이나 λ를 이름만 바꾸어 쓰지 않습니다. K3 Global 생성 계보와 K5 소비 의존성을 구분해 재사용을 구현해야 하므로, 현재 코드의 K 값만 바꿔 기존 RunAll을 호출하면 안 됩니다.

K3 local wall 4.863055시간을 5/3배 하면 K5 local은 약 **8.105092시간**입니다. 추론·보정·평가·export·대기·crash tail을 제외한 계획치이며 실제 완료 시간을 보장하지 않습니다. Global 호환이 불가능하면 추가 24 fit의 이유와 비용을 별도로 기록합니다.

상세 계약·현행 코드의 K3 가정·수정 대상·Global 재사용 조건은 `K5_SUPPLEMENT_PLAN_KO.md`를 참고하십시오. 최신 원고 구성은 Master 권고인 **KEPCO 주 실험 + 외부 검증 절 + 종합 토의**를 유지합니다.

## 6. 병행 실행과 검증의 범위

사용자 지시대로 다른 프로그램의 GPU 프로세스를 검사하거나 타 프로젝트 GPU 사용으로 중단하는 기능을 추가하지 않았습니다. NOFIT와 Plan은 모델/GPU 라이브러리를 사용하지 않는 CPU 분석입니다. 기존 EWELD의 실제 `workspace_lock`은 동일 작업공간 중복 쓰기 방지를 위해 유지하며, VEA 실제 실행 여부는 추측하지 않습니다.

제작 환경에서 원 full prediction/cache 배열과 Windows PowerShell을 직접 실행할 수 없었습니다. 제공 compact 결과의 실제 manifest·981개 고정 텍스트 기록·240개 bank 구조는 확인했으며, 원 배열 누락을 정확히 보고하는 경로도 확인했습니다. 수치·원자료 읽기·재개·K5 계획·추가 설치는 작은 모의 자료로 검증했습니다. 제작 검증 기록과 한계는 `VALIDATION_NOTES_KO.md` 및 `author_validation/`에 있습니다. 실제 개인 PC의 성공을 미리 선언하지 않습니다.

## 근거

- `payload/eweld/configs/diagnostic_k5_v1/authority/`의 최신 Master 검토·작업지시서.
- 승인 원 결과 ZIP SHA256 `94bc9e05eec711ecba5ba460e2d9ab22f70df5fce40b463b3787e1a3594ab9fe`와 동결 실행 fingerprint `826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94`.
- `ACCEPTED_K3_INPUTS.json`의 실제 소비 자료·표·job·bank identity. 가변 CURRENT_PREPARATION을 진단 입력 선택 근거로 사용하지 않습니다.
