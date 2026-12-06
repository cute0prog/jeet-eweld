# EWELD 저장 Spectral K5 실행 도구 V1

**패키지:** `JEET_R1_EWELD_SPECTRAL_K5_EXECUTION_TOOLS_V1.zip`  
**기준:** 2026-12-05 Master의 NOFIT 수용 및 K5 실행기 제작 지시  
**이번 산출물:** 실행 가능한 코드·설정·PowerShell 진입점·검증 기록. 실제 사용자 PC의 K5 production 결과는 아직 생성하지 않았다.

## 1. 바로 실행하는 순서

기존 EWELD 작업공간과 이미 구성한 전용 Python 환경을 사용한다. 현재 PC의 `D:\jeet_eweld`에서 K3 preparation과 accepted K3 결과가 그대로 남아 있어야 한다. 원본 데이터를 처음부터 다시 처리할 필요가 없다.

다운로드한 ZIP을 `D:\tmp`에 저장한 뒤 아래 명령으로 압축을 해제한다. ZIP 안에 최상위 폴더가 들어 있으므로 `-DestinationPath`는 `D:\tmp`로 지정한다.

```powershell
Expand-Archive -LiteralPath 'D:\tmp\JEET_R1_EWELD_SPECTRAL_K5_EXECUTION_TOOLS_V1.zip' -DestinationPath 'D:\tmp'
```

압축 해제 후 아래 파일이 보여야 한다.

`D:\tmp\JEET_R1_EWELD_SPECTRAL_K5_EXECUTION_TOOLS_V1\00_INSTALL.ps1`

### 1단계 — 설치

```powershell
Set-Location 'D:\tmp\JEET_R1_EWELD_SPECTRAL_K5_EXECUTION_TOOLS_V1'
.\00_INSTALL.ps1
```

설치기는 기존 K3 runtime와 공통 작업공간 코드의 해시, 패키지의 파일 목록·크기·SHA256 및 PowerShell 문법을 확인한 후 K5 전용 파일을 추가한다. 같은 파일이 이미 있으면 동일한 해시일 때 재사용한다. 같은 경로에 다른 내용이 있으면 그 파일을 덮어쓰지 않고 중단하며 설치 보고서를 출력한다. 기존 inputs 폴더를 이동시키는 절차는 없다.

### 2단계 — Plan: 실제 입력과 Global 재사용 의존성 점검

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\K5_FORECAST.ps1 -Action Plan
```

Plan은 저장 K5 배정과 기존 preparation을 확인하고 Global 24개에 대해 실제 TRAIN/MONITOR bank, 모델 설정, 원 source/runtime, best binary 및 native constructor 복원 검증을 수행한다. native 모델을 구성하지만 학습·예측은 하지 않는다. TEST 배열도 열지 않는다. 단순 metadata 후보 24개를 검증 성공 24개로 간주하지 않으며 `global_dependencies_verified_on_this_PC`에 이번 PC에서 통과한 실제 개수를 기록한다.

정상적인 Plan은 `PLAN_PREPARED`, Global dependency 24개 검증을 보고한다. Plan 단계의 수치는 **재사용 검증 수**이고 K5 run에 실제로 가져온 완료 수와는 구분된다. 불일치가 있으면 원인별 행과 부분 결과 ZIP이 생성된다.

### 3단계 — Validate: 설치된 환경에서 기술 검증

```powershell
.\eweld\scripts\K5_FORECAST.ps1 -Action Validate
```

Validate는 다음 검사를 수행한다.

1. Global 의존성과 actual 준비 입력 재검사.
2. 설치된 환경에서 합성 fixture SelfTest.
3. 8모델 × (Global 156채널 + local 5개 군집)의 **48개 형상·전이 검사**.
4. seed42의 Global 및 c0 Scratch/Full-FT/L2-SP, 총 **32개 기술 smoke 경로**.

Smoke는 별도 `technical` 폴더에서 Global 최대 50step, local 최대 20step으로 실행한다. production cap을 바꾸지 않는다. 제한된 MONITOR/DEV 구간을 쓰는 기능 점검이며 3seed production 완료나 최종 성능을 뜻하지 않는다. shape48도 48개의 production 학습을 뜻하지 않는다. 설치 후 SelfTest에서는 다운로드 패키지 전용 설치 fixture 3개가 사유를 남기고 skip될 수 있으며, 그 fixture들은 제작 시 패키지에서 별도로 검증했다.

### 4단계 — Run: 전체 고정 K5 실험

```powershell
.\eweld\scripts\K5_FORECAST.ps1 -Action Run
```

같은 source·설정·입력의 Validate 결과가 있으면 그 evidence를 다시 확인해 사용한다. 없으면 Run이 Validate를 먼저 수행한다. 이어서 새 K5 계약을 동결하고, 검증된 Global 24개를 가져온 후 새 local 360개를 학습한다. DEV 보정, TEST 진입 조건 검사, TEST 예측·평가, K3 paired 비교, K5 예측의 기여도 진단, scientific audit, 결과 ZIP 생성까지 이어서 수행한다.

의존성 실패는 해당 state/model에 기록한다. Global 검증 실패를 자동 Global 재학습으로 바꾸지 않는다. 다른 모델의 완료 상태는 보존한다. 형상/smoke의 기술 검증이 실패하면 production에 들어가지 않고 evidence를 반환한다.

### 설치부터 Run까지 한 번에 실행하는 선택지

위 단계를 개별적으로 실행하는 대신 아래 한 명령도 사용할 수 있다. 새 승인을 기다리지 않고 설치·검증·실험으로 이어진다.

```powershell
Set-Location 'D:\tmp\JEET_R1_EWELD_SPECTRAL_K5_EXECUTION_TOOLS_V1'
.\00_INSTALL_AND_RUN.ps1 -Action Run
```

이미 설치 후 `Run`을 시작했다면 이 명령을 다른 창에서 중복 실행하지 않는다. 같은 EWELD 작업공간의 동시 쓰기는 기존 OS lock이 보호한다.

## 2. 이번 실행의 고정 범위

| 항목 | 적용 값 |
|---|---|
| 작업공간 | `D:\jeet_eweld` |
| Python | `D:\jeet_eweld\eweld\.venv_paper310\Scripts\python.exe` |
| 배정 | 저장된 Spectral NN K5, 군집 seed42 |
| 고정 cohort | 순서까지 동일한 156개 업체 |
| 군집 c0–c4 | 41 / 41 / 36 / 18 / 20 |
| 모델 | DLinear, NLinear, TiDE, TSMixer, iTransformer, PatchTST, NBEATS, NHITS |
| 학습 seed | 42, 123, 777 |
| 데이터 구간 | TRAIN 2018–2019 / MONITOR 2020H1 / DEV 2020H2 / TEST 2021 |
| 입력 / 예측 / stride | 504시간 / 24시간 / 24시간 |
| Global | accepted K3의 24개 production 상태를 검증 후 재사용 |
| 새 local | 8 × 3seed × 5군집 × 3방법 = 360개 |
| 전체 logical state | 384개 |
| DEV 보정 | 8모델 × 2방법 × 5군집 = 80cells |
| 모델별 TEST 조건 | 정확한 48개 state 좌표와 10개 3seed 보정cell 완료 |
| 완료 결과표 | summary 64 / seed 192 / cluster 320행 |
| primary TEST support | 기존 K3의 동일 153업체; 실제 keys와 target 배열 대조 |
| 크기 보정 | n0=75, 새 K5 actual TRAIN 참여 수 사용 |

18개 업체 군집은 최소20 경고로 보고한다. 이를 이유로 업체를 빼거나 군집을 합치거나 K3로 자동 복귀하지 않는다. TRAIN 참여 수와 창 수는 실제 bank를 읽어 다시 확인한다. 메인에서 받은 기대값은 각각 41/41/36/18/20개 및 29067/29068/25523/12762/14179 customer-origin 창이다. TEST의 c0–c4 예상 업체 수 40/41/35/17/20을 TRAIN n에 대입하지 않는다.

K3 local checkpoint와 lambda를 K5 label로 바꾸어 가져오지 않는다. 외부 `ReuseRoot`로 다른 local 학습을 가져오는 기능도 이번 K5 범위에서는 허용하지 않는다. 같은 K5 run의 완료 상태·checkpoint를 사용하려면 `Resume`을 쓴다.

원 전이 계약에 허용된 structural Global fallback이 발생하면 해당 local 경로를 새 fit 성공으로 세지 않는다. fallback 수·이유·전이 가능 비율과 Global 동률 여부를 별도로 보고한다. 따라서 360은 계획한 local 경로 수이며, 최종 보고서는 실제 새 fit 수와 structural fallback 수를 나누어 표시한다.

## 3. max_steps와 모델 설정

모델별 설정 객체는 accepted K3와 정확히 동일하다. K5 군집/채널 수에 필요한 구조 차이만 새 계약에 반영한다. 아래 cap은 상한이므로 기존 early stopping에 따라 실제 end step이 더 작을 수 있다.

| 모델 | 기존 Global cap — 재학습 안 함 | K5 local cap | L2-SP alpha |
|---|---:|---:|---:|
| DLinear | 5,000 | 2,000 | 0.0001 |
| NLinear | 5,000 | 2,000 | 0.0001 |
| TiDE | 9,000 | 3,000 | 0.0001 |
| TSMixer | 7,000 | 3,000 | 0.0001 |
| iTransformer | 5,000 | 3,000 | 0.0001 |
| PatchTST | 10,000 | 4,500 | 0.01 |
| NBEATS | 9,000 | 4,000 | 0.0001 |
| NHITS | 9,000 | 4,000 | 0.1 |

lr, batch/sampling, scaler, scheduler, MONITOR early stopping, best-state 복원 정책도 원 설정을 유지한다. 이번 K5 실행은 별도 max_steps/alpha/n0 탐색을 시작하지 않는다. GPU OOM이 나면 batch나 cap을 자동 축소하지 않고 해당 실패와 원인을 남긴다.

## 4. 폴더와 K3 보존

| 용도 | 경로 |
|---|---|
| K5 Python 코드 | `D:\jeet_eweld\eweld\code\jeet_forecast_k5_v1` |
| K5 설정·배정·출처 | `D:\jeet_eweld\eweld\configs\forecast_spectral_k5_v1` |
| K5 PowerShell | `D:\jeet_eweld\eweld\scripts\K5_FORECAST.ps1` |
| 기술 검사/smoke | `D:\jeet_eweld\eweld\results\forecast_spectral_k5_v1\technical` |
| production run | `D:\jeet_eweld\eweld\results\forecast_spectral_k5_v1\runs\main_v1_<fingerprint>` |
| Master 전달 ZIP | `D:\jeet_eweld\eweld\results\forecast_spectral_k5_v1\returns` |
| K5 current pointer | `D:\jeet_eweld\.local\FORECAST_SPECTRAL_K5_CURRENT.json` |
| 실행기 로그 | `D:\jeet_eweld\.local\logs\spectral_k5_<timestamp>_<id>` |

기존 `jeet_forecast_v1`, `forecast_k3_8model_v1`, preparation partition과 K3 current pointer는 K5 설치 대상이 아니다. 원 preparation은 읽어서 사용하며 재작성하지 않는다. 새 `runtime.py`는 원 K3 runtime와 byte-identical이고 SHA256은 다음과 같다.

`c27fe40fd5c668a33b556a0f2bd737f7cf6c84eec696fc87523fa9ec81cfc6d6`

Global 원 생성 specification/fingerprint/job identity는 유지한다. 새 K5 consumer 실행·소스·배정 identity는 별도의 `GLOBAL_DEPENDENCY_PROOF.json`과 `REUSE_AUDIT.json`에 기록한다. 원 summary는 `GENERATION_TRAINING_SUMMARY.json`에 그대로 보존한다. 새로운 consumer라는 이유로 원 Global을 새로 학습했다고 기록하지 않는다.

## 5. 중단·재개·상태 확인

### 중단 후 같은 실험 이어가기

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\K5_FORECAST.ps1 -Action Resume
```

`Run`과 `Resume`의 기본 revision은 모두 `main_v1`이다. 완료된 fit은 검증 후 재사용하며 끝난 작업 전체를 다시 학습하지 않는다. 미완료 job은 committed full checkpoint의 optimizer, scheduler, RNG, sampler와 native loop 상태까지 검사해서 이어간다. 최신 checkpoint가 손상되고 이전 정상 full checkpoint가 있으면 그 지점으로 복구하며 손상 파일도 보존한다. 유효한 full checkpoint가 처음부터 없었던 미완료 job은 원 runtime 정책에 따라 다시 시작하고 `RESTART_UNFINISHED_JOB_NO_COMMITTED_FULL_CHECKPOINT`로 기록한다. 이를 checkpoint resume이라고 보고하지 않는다.

source·설정·입력이 같은 revision의 frozen identity와 달라지면 자동 재개를 거절한다. 완료 가중치나 import proof가 변조된 경우에도 그 파일을 삭제해 자동 재학습하지 않는다. 오류 evidence에 어느 상태가 문제인지 남긴다.

### 실행 중 상태 조회

다른 PowerShell 창에서 아래 읽기 전용 명령을 사용할 수 있다.

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\K5_FORECAST.ps1 -Action Status
```

이 명령은 GPU 사용 프로세스를 조회하지 않는다. 기록된 완료 상태·Global import 수·새 local fit 수·미완료 수를 보고하며, 진행 중 GPU step의 실시간 계측은 worker 로그에서 확인한다.

### 부분 결과만 회수

학습 명령이 끝났거나 중단된 후 실행한다.

```powershell
.\eweld\scripts\K5_FORECAST.ps1 -Action Collect
```

각 실행 명령의 정상 종료 또는 예외 시에도 가능한 범위에서 부분 결과 ZIP을 만든다. 강제 전원 종료/프로세스 종료 등으로 마지막 export가 실행되지 않았다면 `Collect`로 회수할 수 있다. Collect는 기존 text 지표·audit·로그를 포장하며 학습, 예측, 점수 계산을 새로 수행하지 않는다.

### 제한된 작업 후 나중에 이어가기

시간 때문에 일부만 먼저 처리하려면, 예를 들어 다음처럼 새/재개 local job 15개만 시도할 수 있다.

```powershell
.\eweld\scripts\K5_FORECAST.ps1 -Action Run -JobLimit 15
```

`JobLimit`은 새로 시도하거나 재개하는 production local job 수를 제한한다. Global 의존성 확인·가져오기는 이 수에 포함하지 않는다. 이미 완료된 상태는 유지되며 전체 계획384/80은 줄어들지 않는다. 이후 옵션 없이 `Resume`하면 나머지를 진행한다. `-Models 'dlinear,nlinear'`, `-Seeds '42'`도 Run/Resume/TrainDev에만 적용할 수 있다. subset은 별도 primary 성공으로 계산하지 않으며, 모든 3seed가 준비되지 않은 모델의 TEST는 열리지 않는다.

## 6. 종료 코드와 문제 확인

| 코드 | 의미와 다음 확인 |
|---|---|
| 0 | 요청한 단계 정상 반환. Plan/Validate의0을 production 완료로 읽지 않는다. |
| 2 | PARTIAL. subset/JobLimit 또는 일부 실패로 고정 전체 범위가 아직 미완료다. 완료 상태와 부분 결과는 보존한다. |
| 1 | 실행/검증 오류. console, failure record와 결과 ZIP에서 원인을 확인한다. |
| 130 | Python에서 포착한 사용자 중단. OS가 직접 종료한 경우에는 다른 종료 코드가 남을 수 있다. |

파일 점검 프로그램의 일시적인 sharing denial은 관련 I/O에서 제한된 retry/backoff로 처리한다. 계속 거절되면 작업을 중단하고 로그를 남긴다. 무한 재시도, 임의 파일 삭제, 입력 폴더 이동으로 해결하지 않는다. `WORK.lock` 파일이 남아 있는 것만으로 작업이 실행 중인 것은 아니며 OS lock 소유권을 기준으로 한다. 파일을 수동 삭제해 동시 쓰기 보호를 해제하지 않는다.

## 7. VEA와 병행 실행

이 K5 경로에는 외부 GPU PID 검사, 다른 학습 작업을 이유로 한 실행 차단, 프로젝트 간 GPU mutex/lease 획득을 넣지 않았다. VEA 작업과 병행할 수 있다. GPU 장치 사용 가능 여부와 모델의 실제 실행 성공 여부는 기술 검사에서 확인한다. 같은 `D:\jeet_eweld`에 두 개의 쓰기 작업을 동시에 시작하면 기존 EWELD 작업공간 lock이 중복 쓰기를 막는다.

로그의 wall time은 해당 호출에서 관측한 시간이다. VEA 병행 여부를 측정하지 않았으므로 독점 GPU 성능이나 실제 병행 관측으로 해석하지 않는다.

## 8. Master에 전달할 결과

완료 또는 부분 종료 때 콘솔에 다음 이름의 정확한 경로, SHA256, receipt 경로가 출력된다.

`D:\jeet_eweld\eweld\results\forecast_spectral_k5_v1\returns\JEET_R1_EWELD_SPECTRAL_K5_RESULT_<UTCtimestamp>_<id>.zip`

최종 검토에는 마지막 Run/Resume 또는 그 직후 Collect에서 출력한 결과 ZIP을 전달한다. 런처 오류가 생긴 경우 `.local\logs`의 별도 launcher ZIP은 실행기 진단용이며 이 결과 ZIP을 대신하지 않는다.

주요 내용을 다음과 같이 제공한다.

| 파일/영역 | 내용 |
|---|---|
| `RETURN_SUMMARY.json`, `SUMMARY_64.csv` | 고정64행, 완료/미완료, 원 execution audit 상태 |
| `EXECUTION_CONTRACT.json`, `SOURCE_MANIFEST.json` | 새로운 K5 계약과 원 소스 계보 |
| `JOB_REGISTER.csv` |384 state 좌표, Global 재사용·새 fit·fallback·누락 구분 |
| `GLOBAL_DEPENDENCY_PROOF.json`, `REUSE_AUDIT.json` | 각 Global 원 generation과 K5 consumer 및 실제 검증 근거 |
| `calibration/CALIBRATION.json` |80cells, lambda, actual TRAIN n, reliability factors |
| `evaluation/` |64 summary,192 seed,320 cluster 및 customer 지표·support |
| `K3_K5_TEST_SUPPORT_AUDIT.json/.csv` | 공통153의 실제 origin/target 대조 결과 |
| `comparison_k3/` | K3/K5 paired MAE·RMSE·sMAPE, 고객별 gain/harm/tie와 방법 비교 |
| `evaluation/TARGET_BIN_CONTRIBUTIONS.csv` | 새 K5 예측에 대한 zero/low-positive/other-positive/signed 기여 |
| `TRAINING_COST.csv`, `BUDGET_DIAGNOSTIC.json` | 원 Global 과거비용, 새 local비용, 검증·추론·보정·평가의 분리 |
| `EXECUTION_AUDIT.json` | 실행의 과학적 audit. ZIP 무결성 검사와 별개다. |

일반 결과 ZIP은 코드·설정·텍스트 evidence와 집계표 중심이다. 실제 가중치, full checkpoint, 대형 예측 NPZ, 원본/시간별 cache 및 venv는 포함하지 않는다. 크기 제한으로 제외한 text 파일도 `omitted_text_evidence`에 경로·사유를 기록한다. 모든 원본 결과는 로컬 run에 남는다. 재개에 필요한 전체 binary는 다음 PackTransfer로 옮긴다.

## 9. 다른 PC로 실험 이어가기

현재 실행이 끝나거나 중단된 상태에서 전체 재개 묶음을 만든다.

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\K5_FORECAST.ps1 -Action PackTransfer -Destination 'D:\jeet_transfer'
```

도구는 `D:\jeet_transfer\JEET_EWELD_SPECTRAL_K5_TRANSFER_<timestamp>_<id>.zip`의 실제 이름과 SHA를 출력한다. 이 묶음에는 K5 run/checkpoint/예측, 사용한 preparation, accepted K3 Global24의 원 생성 자료, paired 평가표와 실제 TEST support 대조용 K3 reference bank가 포함된다. K3 local 가중치, raw inputs, Git 저장소와 가상환경은 복사하지 않는다. 소비된 준비 cache와 source는 포함하므로 큰 파일일 수 있다.

받는 PC에는 기존 EWELD 작업공간과 동일한 package 환경을 준비하고 이 K5 패키지를 설치한다. 가상환경을 ZIP에서 복원하지 않는다. 실제 출력된 ZIP 이름을 다음 `-Bundle`에 넣는다.

```powershell
Set-Location 'D:\jeet_eweld'
$K5Bundle = 'D:\jeet_transfer\실제_출력된_TRANSFER_파일명.zip'
.\eweld\scripts\K5_FORECAST.ps1 -Action VerifyTransfer -Bundle $K5Bundle
.\eweld\scripts\K5_FORECAST.ps1 -Action RestoreTransfer -Bundle $K5Bundle
.\eweld\scripts\K5_FORECAST.ps1 -Action Resume
```

Verify는 ZIP 무결성과 허용 경로·계보를 검증한다. Restore는 다른 내용을 가진 기존 파일을 덮어쓰지 않는 add-only 방식이며 동일 파일은 재사용한다. 생성 identity와 consumer identity를 같은 것으로 바꾸지 않는다. 이후 Resume이 실제 설치된 runtime·checkpoint 의미적 호환성을 다시 확인한다. 다른 GPU 간 수치의 완전 동일성을 transfer 무결성 PASS만으로 보장하지 않는다.

작업공간 경로를 바꾼 경우 실제 설치와 모든 launcher에 동일한 `-Root '새절대경로'`를 지정한다. 예제의 기본 경로는 사용자가 정한 `D:\jeet_eweld`다.

## 10. 해석과 audit 원칙

K5는 이미 2021 TEST를 관측한 뒤 수행하는 군집 수·분할 민감도 실험이다. K3를 주 결과로 보존한다. membership, size factor, 모델별 채널 수, local 모델 수 및 전체 계산비용이 함께 달라지므로 순수 K만의 인과효과나 세 군집 알고리즘 전체의 강건성을 주장하지 않는다.

sMAPE 정의, 0/음수 처리, mask와 support는 유지한다. K5 결과를 좋게 보이게 하기 위한 0 제거·고객 제외·epsilon 조정·clipping은 하지 않는다. low-positive 기여는 업체별 TRAIN positive P10을 사용하며 TEST에서 임계값을 새로 고르지 않는다. 실패나 비유한 값은 원153분모의 누락으로 기록하고 성공 업체만 평균하여 primary 점수를 만들지 않는다. 고객별 seed 지표를 먼저 평균한 뒤 고객 동일 가중으로 집계하며 153×3을 독립 고객459개로 취급하지 않는다. 새 p값/CI는 이번 범위에 없다.

local 학습 전용 8.105092시간은 기존 K3 시간에서 환산한 계획치다. 의존성 검증, 기술 smoke, cold start, DEV/TEST 예측, 보정, 평가/audit, 파일 압축·이동 및 실패 재시도는 별도로 소요된다. 비용표의 worker/command/stage 시간은 서로 겹칠 수 있으므로 단순 합산하지 않는다. 원 Global의 과거 학습시간도 이번 K5 새 학습시간에 더하지 않는다.

## 11. 제작 시 확인 범위와 실제 PC 확인 범위

제작 환경에서는 실제 위험에 대한 합성 unit/integration fixture, Python3.10 문법 호환 검사, 소스·모델 설정·membership 해시 대조, 설치 manifest/ZIP 검사 및 transfer 왕복 검증을 수행한다. 최종 개수와 자세한 결과는 동봉 `qa/BUILD_VALIDATION.json`과 console 기록을 기준으로 한다.

Windows PowerShell native parser, 실제 Python3.10/Torch2.5.1+cu121/neuralforecast3.1.9 환경, GPU native shape/smoke, 실제 고객 데이터 bank, 실제 Global binary24개 검증 및 production360개 학습은 이 제작 환경에서 실행하지 않았다. PowerShell parser는 사용자 PC의 설치/실행 단계에서, 나머지 기술 검증은 Plan/Validate에서 수행한다. 제작 fixture PASS를 production PASS로 기록하지 않는다.

## 12. 출처와 패키지 구성

최신 Master 지시와 결정은 `authority/master/`에 보존했다. 원 설계·source_snapshot을 담은 Master의 내부 ZIP도 같은 출처 폴더에 그대로 포함한다. 새 실행 코드가 사용하는 권한·계약은 `payload/eweld/configs/forecast_spectral_k5_v1/authority/`의 **K5** 문서다. 같은 폴더의 K3 문서는 원 실험 출처로 보존한 자료이며 현재 K5 구조를 대체하지 않는다.

`PACKAGE_PAYLOAD_MANIFEST.json`은 설치 대상만, `PACKAGE_MANIFEST.json`은 전체 도구 패키지를 기록한다. 자체 manifest의 자기해시는 순환시키지 않으며 최종 ZIP의 SHA256은 배포 기록에서 확인할 수 있다. 상세 구현 대응과 추가 검증 범위는 `SPECTRAL_K5_SOURCE_REVIEW_KO.md`를 참고한다.
