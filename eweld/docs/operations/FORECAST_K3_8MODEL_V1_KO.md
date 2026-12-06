# EWELD K3 8모델 추가 검증 실행 안내 V1

기준일: **2026-12-05 KST**. 적용 루트는 `D:\jeet_eweld`, 전용 저장소는 `cute0prog/jeet-eweld`입니다.

이 도구는 Master가 확정한 **기존 Spectral K3, cluster seed 42, 156개 업체 및 66·48·42 배정**으로 8모델 검증을 실행합니다. 현재 준비 캐시를 읽으며 원자료 재처리나 군집 재적합은 수행하지 않습니다. 과거 K5 구조 비교와 B3/B4 결과는 기존 기록으로 남습니다. 20개는 경고 기준이며 새 실행을 차단하는 하한이 아닙니다.

이번 패키지를 작성한 환경에서는 실제 Windows PowerShell, PyTorch, NeuralForecast 또는 GPU 학습을 실행하지 않았습니다. 포함된 제작 검증 보고서는 순수 Python/NumPy 및 가상 파일 fixture의 검사 결과입니다. 사용자 PC의 `Shape`와 `Smoke`에서 실제 고정 패키지·모델·GPU 동작을 확인하고 별도로 기록합니다.

## 1. 현재 폴더와 새 파일

| 위치 | 역할 | Git 관리 |
|---|---|---|
| `D:\jeet_eweld\tools` | 기존 JEET 준비·Git 명령 | 예 |
| `eweld\code\jeet_forecast_v1` | 이번 실행기, 원 소스 보관본, 계산·감사 모듈 | 예 |
| `eweld\configs\forecast_k3_8model_v1` | Master 원문, 소스 manifest, 구체 설정 template | 예 |
| `eweld\scripts\15_FORECAST_K3_8MODEL.ps1` | 새 실행 명령 | 예 |
| `eweld\tests\forecast_k3_8model_v1` | 재개·값/키·수식·이동·보고 fixture 및 제작 검증 기록 | 예 |
| `eweld\inputs` | 현재 원자료 | 기존 제외 정책 유지 |
| `eweld\cache\preparation\2620879bb86bcdc1e322eeaf\preparation` | 현재 확정된 준비 캐시 | 제외, PC 이동 패키지에 포함 |
| `eweld\.venv_paper310` | 이 PC의 전용 Python 환경 | 제외, 다른 PC에서 다시 생성 |
| `eweld\results\forecast_k3_8model_v1\technical` | 실제 Shape/Smoke와 시간 측정 | 제외 |
| `eweld\results\forecast_k3_8model_v1\runs` | 고정 계약별 본 실행·checkpoint·보정·평가 | 제외 |
| `eweld\results\forecast_k3_8model_v1\returns` | 검토용 작은 결과 ZIP | 제외 |
| `.local\FORECAST_K3_8MODEL_CURRENT.json` | 현재 본 실행 위치와 계약 hash | 로컬 운영 기록 |

`00_INSTALL.ps1`은 새 이름 공간의 파일만 추가합니다. 기존 파일과 내용이 같으면 재사용하고, 같은 새 경로에 다른 내용이 있으면 덮어쓰지 않고 충돌을 알립니다. `inputs` 폴더를 이동하지 않습니다. 준비 포인터, 원 데이터, 기존 가상환경, Git index/commit도 변경하지 않습니다.

## 2. 설치

압축을 `D:\tmp`에 풀어 다음 파일이 존재하게 합니다.

`D:\tmp\JEET_R1_EWELD_K3_8MODEL_FORECAST_TOOLS_V1\00_INSTALL.ps1`

Windows PowerShell에서 실행합니다.

```powershell
Set-Location 'D:\tmp\JEET_R1_EWELD_K3_8MODEL_FORECAST_TOOLS_V1'
.\00_INSTALL.ps1
Set-Location 'D:\jeet_eweld'
```

다운로드한 스크립트 실행 차단이 실제로 표시되는 경우에만, 이 PowerShell 창에 한정해 아래를 적용한 후 다시 실행합니다.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

설치기는 실행 전 Windows PowerShell native parser와 패키지 manifest를 확인합니다. 생성한 설치 증거 ZIP은 `D:\tmp\EWELD_K3_8MODEL_INSTALL_REPORTS`에 남습니다. 재실행 가능한 설치이며, 기존 파일을 강제 삭제하는 방식으로 처리하지 않습니다.

## 3. 주말 권장 실행 순서

### 3.1 현재 자산·환경 확인

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Inspect
```

현재 준비 포인터, K3 membership/W168 hash, 고정된 업체 순서와 원 소스 hash, Python·Torch·NeuralForecast·Lightning·NumPy 등 실제 버전을 확인합니다. 환경을 설치하거나 교체하는 명령이 아닙니다.

기본 device는 `auto`이며 처음 측정할 때 CUDA가 확인되면 `gpu`, 없으면 `cpu`로 구체화하여 기술 기록과 계약에 남깁니다. 본 실행 도중 GPU/CPU를 임의 전환하지 않습니다. CPU로 판정되면 장시간 실행 전에 보고서의 실행 장치를 확인하십시오. GPU 프로세스 PID 개수만 보고 화면 표시용 프로그램을 학습 작업으로 단정하지 않습니다.

8모델 × 3seed × 10상태 = **240상태**가 재사용 전 계획입니다. 과거 파일이 보이지 않으면 새 실행으로 계획하며, 이전 DLinear 30개가 있다고 가정해 210개로 보고하지 않습니다.

### 3.2 모든 모델의 실제 형상과 전이 검사

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Shape
```

8모델 모두에 대해 Global 156채널/업체 및 local 66·48·42를 검사합니다. 합계 32개 차원 경로입니다. 실제 native constructor, normalization/window API, forward, 유한 출력, history mask, future-target 값 변경 불변성, state 저장·복원, Global→local 파라미터 이름/shape/호환 비율을 확인합니다. 실제 fit은 이 단계에서 하지 않습니다.

TSMixer/iTransformer의 `n_series`가 바뀌므로 일부 텐서가 달라질 수 있습니다. 원 정의의 호환 비율에 해당하는 구조적 fallback만 별도로 기록합니다. 일반 오류나 학습 실패는 fallback으로 숨기지 않습니다.

### 3.3 짧은 학습부터 DEV 보정·지표까지 연결

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Smoke
```

필요하면 Shape를 먼저 확인한 뒤, **각 모델 seed42 Global + cluster0 Scratch/FullFT/L2-SP**를 실행합니다. 총 32경로이며 구조적 fallback은 신경망 학습 성공 수에 포함하지 않습니다.

Global cap 50, local cap 20 이내, 첫 7일 MONITOR와 DEV를 사용합니다. TRAIN 입력과 H504/h24는 본 실행과 같습니다. 모든 모델의 실제 fit, checkpoint, 예측, DEV lambda grid, fixed/hierarchical 처리, 결과 표 생성을 확인합니다. 기술 검사만 하는 것이므로 **한 seed에서 산출한 기술용 reliability/보정 결과를 최종 3seed 결과에 붙이지 않습니다.**

완료된 동일 Smoke는 상태·파일 hash·정확한 입력/예측 키를 검증하고 그대로 재사용합니다. 반복 실행이 완료 기록을 다른 값으로 바꾸지 않습니다. 원 모델 학습을 한 번씩 최소한으로 끝에서 끝까지 확인하려는 주말 목적은 이 단계가 우선입니다.

추가로 작은 회귀 fixture를 사용자 PC에서도 확인하려면 선택적으로 실행할 수 있습니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action SelfTest
```

이 명령은 임시 가상 데이터·파일에 대한 테스트이며 실제 EWELD 학습 또는 GPU 검사로 집계하지 않습니다.

### 3.4 본 실행 계약 고정

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Freeze
```

Shape와 32경로 Smoke가 통과한 경우에만 구체적인 실행 장치, 버전, 모델별 batch/cap/alpha/LR, 실제 TRAIN/MONITOR/DEV digest, 업체 순서, 소스 hash, 기술 증거를 `EXECUTION_CONTRACT.json`에 고정합니다. 이 단계까지 2021 TEST 배열은 열지 않습니다.

Smoke의 `TRAINING_COST.csv`, `TIMING_PROJECTION.csv`, `BUDGET_DIAGNOSTIC.json`에 실측 시간과 대략적인 cap 기준 추정을 기록합니다. 전체 시간은 checkpoint I/O·DEV/TEST 예측·평가·일시 중지 등을 제외한 계획 참고치입니다. 특정 모델의 기술 측정이 없으면 전체 추정을 숫자 0으로 만들지 않고 미확인으로 남깁니다.

### 3.5 첫 seed 전체 8모델부터 실행

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action TrainDev -Seeds '42'
```

seed42의 8모델 × 10상태 = 80경로를 먼저 실행합니다. 기존 완료 상태는 확인 후 건너뛰고 나머지 작업을 진행합니다. 첫 seed만 끝난 경우 전체 240경로가 미완료이므로 `PARTIAL`/exit 2가 정상입니다. 이때도 DEV 예측과 결과 ZIP을 보존합니다.

작업 수를 더 제한하려면 다음과 같이 실행할 수 있습니다. `JobLimit`는 이 호출에서 새로 학습하거나 재개/가져올 작업 수를 제한하며, 전체 계획표를 잘라내지 않습니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action TrainDev -Seeds '42' -JobLimit 4
```

특정 모델을 먼저 확인하는 예입니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action TrainDev -Models 'dlinear,nlinear' -Seeds '42'
```

모델과 seed 실행 순서는 항상 선언된 순서를 유지합니다. 기본 전체 실행은 seed42의 모든 모델을 먼저 마친 뒤 seed123, seed777 순으로 진행합니다.

## 4. 전체 실행과 중단 후 재개

처음부터 연결해서 실행하려면 다음 한 명령을 사용합니다. 별도의 승인 질문 없이 필요한 단계들을 수행합니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action RunAll
```

이미 일부를 실행했거나 다른 PC로 옮긴 뒤에는 다음을 사용합니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Resume
```

`RunAll`과 `Resume`은 현재 revision의 고정 계약과 파일을 검사하고, 완료된 작업을 재적합하지 않습니다. 새 실행이면 Inspect/Shape/Smoke/Freeze를 수행합니다. 고정된 실행이면 미완료 학습, DEV 예측, 3seed 보정, 가능한 모델의 TEST 평가와 결과 반출을 이어갑니다.

중단하려면 PowerShell에서 `Ctrl+C`를 한 번 누르고 종료·반출 기록이 끝날 때까지 기다립니다. 실행기는 자신이 생성한 학습 자식 프로세스만 중지합니다. VEA나 다른 프로그램을 종료하지 않습니다. 마지막으로 정상 저장한 전체 checkpoint까지 재개할 수 있으며, 저장 이후의 미완료 step은 다시 수행할 수 있습니다.

진정한 재개 조건은 모델 가중치와 함께 optimizer moments, scheduler, Python/NumPy/Torch/CUDA RNG, global step, 샘플러 순서, native loop, early-stop patience, MONITOR 이력 및 best state가 일치하는 것입니다. 최신 파일이 손상되었으면 검증 가능한 이전 전체 checkpoint를 사용할 수 있고 그 사실을 기록합니다. 둘 다 불완전하면 자동으로 새 optimizer를 만들어 동일 재개라고 표시하지 않습니다. 첫 checkpoint 이전에 중단되어 다시 시작하는 경우도 별도 attempt와 재시작 상태를 남깁니다.

학습에 성공했지만 예측 중 실패한 상태는 학습 완료를 보존한 채 해당 예측을 다시 확인합니다. 하나의 학습 실패 때문에 전체 240개를 처음부터 다시 실행하지 않습니다.

## 5. 본 학습 설정과 max step 해석

| 모델 | Global cap | local 공통 cap | L2-SP alpha | Global/Scratch LR | FullFT/L2-SP LR |
|---|---:|---:|---:|---:|---:|
| DLinear | 5,000 | 2,000 | 0.0001 | 0.001 | 0.0002 |
| NLinear | 5,000 | 2,000 | 0.0001 | 0.001 | 0.0002 |
| TiDE | 9,000 | 3,000 | 0.0001 | 0.0005 | 0.0001 |
| TSMixer | 7,000 | 3,000 | 0.0001 | 0.0005 | 0.0001 |
| iTransformer | 5,000 | 3,000 | 0.0001 | 0.0005 | 0.0001 |
| PatchTST | 10,000 | 4,500 | 0.01 | 0.0003 | 0.00006 |
| NBEATS | 9,000 | 4,000 | 0.0001 | 0.001 | 0.0002 |
| NHITS | 9,000 | 4,000 | 0.1 | 0.001 | 0.0002 |

위 cap/alpha는 Master가 채택한 원 실험 출발 설정이며 EWELD의 최적값을 찾았다는 뜻이 아닙니다. 별도 standalone B5나 cap×alpha 전수 탐색을 선행시키지 않습니다.

Global은 validation interval 200, patience 6, checkpoint interval 500입니다. Local 세 방법은 같은 cap/batch/validation interval 100/patience 8/checkpoint interval 250을 사용합니다. LR은 원 정의대로 방법별 배율만 다릅니다. StepLR의 step_size 2500, gamma 0.5를 유지하여 cap을 늘린다는 이유로 학습률 감소 시점도 함께 바꾸지 않습니다. MONITOR에서 선택한 best state를 복원한 뒤 예측합니다.

batch는 H504와 현재 EWELD 크기에서 먼저 측정할 구체적인 실행 출발값입니다.

| 모델 | series batch / valid batch | windows batch | inference windows batch |
|---|---:|---:|---:|
| DLinear/NLinear | 64 / 64 | 128 | 128 |
| TiDE | 64 / 64 | 64 | 128 |
| TSMixer | 156 / 156 | 8 | 8 |
| iTransformer | 156 / 156 | 4 | 4 |
| PatchTST | 32 / 32 | 32 | 64 |
| NBEATS/NHITS | 64 / 64 | 64 | 128 |

다변량 모델에서는 series batch 값으로 고정 채널을 제거하거나 순서를 바꾸지 않습니다. 모든 고정 채널을 유지한 origin batch를 사용합니다. 실제 MONITOR는 모든 허용 창을 inference batch로 나누어 native validation에 전달합니다. 명시된 `valid_batch_size`를 기록하되, 외부 MONITOR loader가 그 값으로 고객을 다시 샘플링한다고 주장하지 않습니다.

best step, end step, cap, 실제 stop reason, validation curve, 시간 및 메모리를 저장합니다. **`max_steps reached`만으로 미수렴이라고 판정하지 않습니다.** MONITOR 후반 곡선과 DEV 자료를 보고 제한된 변경이 필요하면 새 revision을 사용합니다. 이미 관측한 2021 성능을 근거로 cap/alpha를 선택하는 절차는 제공하지 않습니다.

### 필요한 경우에만: 고정 전에 batch/cap 변경

실제 OOM 또는 MONITOR/DEV 근거가 있으면 먼저 결과 ZIP을 남깁니다. 변경된 설정은 `.local\FORECAST_K3_8MODEL_SETTINGS_<revision>.json`에 별도로 둡니다. 원 template와 이미 Freeze한 계약을 편집하지 않습니다. 같은 모델의 local 세 방법에 공통 설정을 적용합니다.

다음은 PatchTST의 window batch를 줄일 필요가 **확인된 경우**의 예입니다. 평소에는 실행할 필요가 없습니다.

```powershell
Set-Location 'D:\jeet_eweld'
$revisionName = 'batch_r2'
$settingsFile = '.\eweld\configs\forecast_k3_8model_v1\EXECUTION_CONTRACT_TEMPLATE.json'
$settings = Get-Content -LiteralPath $settingsFile -Raw -Encoding UTF8 | ConvertFrom-Json
$settings.models.patchtst.batch_profile.windows_batch_size = 16
$settings.models.patchtst.batch_profile.inference_windows_batch_size = 32
$settings.budget_revision = [pscustomobject]@{
    revision_id = $revisionName
    reason = 'Replace this example with the observed MONITOR/DEV or memory evidence'
    evidence_phase = 'MONITOR_OR_DEV'
    recorded_before_test = $true
    recorded_before_freeze = $true
}
$settings | ConvertTo-Json -Depth 40 | Set-Content -LiteralPath ('.\.local\FORECAST_K3_8MODEL_SETTINGS_' + $revisionName + '.json') -Encoding UTF8
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Smoke -Revision $revisionName
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Freeze -Revision $revisionName
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action TrainDev -Revision $revisionName -Seeds '42'
```

이 예시는 기존 증거를 덮어쓰는 명령이 아닙니다. 설정을 변경한 모델은 새 identity로 계산합니다. H504/h24, cohort/partition, 단위, seed matrix, split, zero/mask 정책 등은 이 bounded override로 바꿀 수 없습니다. 실제 source/runtime 변경도 기존 Freeze에 끼워 넣지 않습니다.

## 6. 데이터·보정·평가 계약

TRAIN은 2018–2019, MONITOR는 2020년 상반기, DEV(selection)는 2020년 하반기, TEST는 2021년입니다. 모든 구간은 시작 포함·끝 제외입니다. origin은 매일 00시, 이력 504시간, 예측 24시간이며 target 전체가 해당 역할 구간 안에 있어야 합니다. origin 이전의 허용된 history는 이전 구간에서 이어질 수 있습니다.

15분 구간 에너지 kWh 네 개의 합을 시간 kWh로 사용합니다. EWELD의 released-value mask, history presence 95%(504시간 중 최소479), complete24 target을 유지합니다. unavailable 저장값 0과 mask0을 구분하며 관측 0 또는 유한 음수를 삭제·변환하지 않습니다. 예측값을 0으로 clipping하지 않습니다. 코호트 선정에는 기존 2020 presence 조건도 포함되어 전체 절차를 TRAIN-only라고 설명하지 않습니다.

다변량 TSMixer/iTransformer는 허용 origin의 합집합을 사용합니다. 특정 origin에 target이 허용되지 않은 채널은 target mask0으로 학습·평가 대상에서 제외하지만 그 채널의 허용된 과거 history는 유지합니다. history가 전부 없는 비활성 채널은 native robust scaler의 비유한 값 전파를 막는 명시적 neutral normalization(shift0/scale1/history0/mask0)을 적용합니다. 관측값을 만들어 채우는 imputation은 하지 않습니다. 해당 adapter와 scalar/channel 동작을 Shape에 기록합니다.

FullFT와 L2-SP는 각각 DEV에서 별도 lambda grid(0, 0.05, …, 1)를 계산합니다. 원 O1 정의에 따라 cluster 내 허용 target 행들의 seed별 MAE를 계산한 뒤 seed 평균으로 선택합니다. 최솟값의 1.001배 이내 중 가장 작은 lambda를 택하며, 최적 MAE가 정확히0이면 정확히0 후보만 허용합니다. 고객 균등 최적화 진단을 원 O1 대신 조용히 적용하지 않습니다.

hierarchical lambda는 원 수식의 개선빈도, 실제 local TRAIN 업체수 n/(n+75), 개선율 안정성 요소와 0.05 단위 Python ties-to-even 반올림을 유지합니다. 안정성의 gain 단위는 percentage point, floor는 0.10, 표본 SD는 ddof1입니다. n은 실제 TRAIN 업체수이며 TEST 고객 수나 window 수가 아닙니다. 구조적 Global fallback은 n=0, lambda0, 별도 상태입니다.

최종 8출력은 Global, Scratch, FullFT raw/fixed/hierarchical, L2-SP raw/fixed/hierarchical입니다. 고객·seed마다 MAE/RMSE/sMAPE 등을 계산하고 동일한3seed 평균을 구한 뒤 고객을 균등 평균합니다. seed별 예측을 먼저 평균해 ensemble 오차를 계산하지 않습니다. Global MAE가0인 상대 개선율은 NA, sMAPE 0/0은0으로 처리합니다. 실패한 seed를 제외해 2seed 평균을 최종3seed 성능으로 만들지 않습니다.

2021 참조값153고객/51,360 origins는 정합성 참고치입니다. 실제 고객·origin·target/mask와 예측 키를 검증하며, 개수만 같은 것을 동일 데이터로 보지 않습니다. 미래가 모두0이거나 결과가 불리한 고객을 추가로 제외하지 않습니다. Seasonal naïve24/168은 같은 원 키에서 계산하고 donor가 없는 행은 자체 availability mask로 남깁니다. 해당 paired 비교의 공통 유효 key 수를 보고하며 신경망 주 평가 support를 줄이지 않습니다.

월별·군집별·고객별·seed별 오차, negative gain(<0), severe gain(≤−5 percentage points), coverage 및 fallback을 출력합니다. CI/p-value를 생성했다고 표시하지 않습니다. **2021은 B3에서 이미 관측한 기간이므로 이번 결과는 post-hoc external extension**으로 기록하며 새 confirmatory holdout이라고 부르지 않습니다.

## 7. 보정·시험 평가를 따로 실행하기

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Calibrate
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Evaluate
```

Calibrate는 DEV만 읽습니다. Evaluate는 각 모델에서 3seed의30경로와6개 local-method×cluster 보정 cell이 완료되어야 해당 모델의 새 TEST 예측을 허용합니다. 다른 모델이 실패해도 완료된 모델은 평가할 수 있으나 전체64행에서 미완료 모델은 명시적으로 남고 전체 완료로 보고하지 않습니다.

평가 과정에서 정확한 예측 키/원 target, best-state hash, DEV 계수 lineage, 3seed coverage, support 및 결과 표 hash를 확인합니다. `EXECUTION_AUDIT.json`의 PASS는 이 실행 계약 검사에 대한 결과이며 독립적인 과학적 재현이나 논문 수용 판정을 뜻하지 않습니다. 889개 원/캐시 전체를 별도 전수 재감사했다고 보고하지 않습니다.

## 8. 과거 DLinear 상태 재사용

현재 PC에 과거 완료 산출물이 있으면 위치를 명시하여 읽기 전용 후보 조사부터 할 수 있습니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Inspect -ReuseRoot 'D:\prior_EWELD_evidence'
```

위 경로는 예시입니다. 실제 폴더가 없으면 옵션을 붙이지 않습니다. 새 로컬 ZIP 포장 hash가 이전과 다르다는 이유로 모두 재학습시키거나, 업체수/K3가 같다는 이유로 옛 모델을 재사용하지 않습니다.

자동 가져오기는 관련 TRAIN/MONITOR 값·mask·window digest, fixed membership/order, H/scaler/model/seed/init, source/runtime, cap/LR/scheduler/earlystop, best bytes까지 새 scientific identity와 정확히 일치하는 완료 fit만 지원합니다. 준비/Smoke를 본 학습으로 재사용하지 않습니다. 가져온 완료 fit은 `IMPORTED_VERIFIED`, 원본 위치와 파일 hash, 완료-fit 재사용이며 optimizer 재개가 아니라는 사실을 기록합니다. 예측과 DEV 계수는 현재 계약 아래 다시 검증/계산합니다.

기존 B3 형식에 이러한 입증 자료가 없으면 `LEGACY_NOT_PROVEN`으로 남습니다. 원 B3 승인 결과를 무효화한다는 뜻이 아닙니다. 이 상태를 억지로 변환해 새 완료 fit으로 세지 않습니다. 특히 기존 cap2000과 새 Global cap5000 같은 차이는 그대로 기록되어야 합니다. 완전히 입증된30개가 존재할 때만 신규210개가 가능하며 현재 시점에 그 숫자를 확정하지 않습니다.

## 9. 결과 ZIP과 오류 확인

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Status
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Export
```

Status는 학습이 도는 중에도 읽을 수 있습니다. Export는 안정적인 스냅샷을 위해 실행기가 쓰기 중이면 기다렸다가 실행하십시오. 주요 명령 종료 시에는 같은 작업 lock 아래에서 자동으로 결과 ZIP을 생성합니다.

검토용 ZIP 위치는 `eweld\results\forecast_k3_8model_v1\returns\JEET_R1_EWELD_K3_8MODEL_RESULT_*.zip`입니다. ZIP과 SHA sidecar, receipt가 생성됩니다. 미완료나 실패해도 가능한 증거를 묶습니다. 아주 초기 환경/포인터 실패는 diagnostics 자료로 구분합니다. Launcher 자체 실패 증거와 실제 실행 결과 ZIP을 혼동하지 마십시오.

| 표시 | 의미 |
|---|---|
| exit0 | 요청한 단계가 정상 종료. Shape/Smoke/Freeze 성공은 전체 실험 완료와 별개 |
| exit2 / PARTIAL | 240경로·3seed·64행 중 일부가 미완료. 첫 seed만 요청했을 때도 해당 |
| exit1 | 해당 명령/검사 실패. 실제 traceback과 실패 단계 유지 |
| exit130 | 사용자 중단 기록 |
| artifact integrity PASS | 결과 ZIP의 파일 hash/CRC 검사 성공 |
| execution audit PASS | 기록된 입력·학습·보정·평가 실행 계약 검사 성공 |
| STRUCTURAL_GLOBAL_FALLBACK | 원 전이 정의상 Global 사용. 새 local 신경망 fit 성공으로 세지 않음 |
| BLOCKED_GLOBAL_DEPENDENCY | 같은 모델·seed의 Global이 아직 준비되지 않은 local 전이 대기 |

Windows 검사 프로그램이 파일을 사용 중이면 짧은 재시도 후에도 오류가 날 수 있습니다. 이 도구는 부분 산출물과 원 실패를 보존합니다. 로그/ZIP 경로를 확인하고 접근이 해제된 뒤 동일 Resume를 실행하십시오. 입력 또는 checkpoint를 임의 삭제하거나 `git reset/clean/force`로 해결하지 않습니다.

## 10. Git에 코드 저장

새 코드와 설정은 기존 Save helper가 관리하는 `eweld/code`, `configs`, `scripts`, `docs`, `tests` 아래에 있습니다. 학습 프로세스를 종료한 뒤 다음을 실행합니다.

```powershell
Set-Location 'D:\jeet_eweld'
.\tools\JEET.ps1 -Action Save -Message 'Add Master-approved EWELD K3 eight-model forecast toolkit V1'
.\tools\JEET.ps1 -Action Push
```

Save는 이 PC의 local commit, Push는 GitHub 반영입니다. 이 패키지는 자동으로 commit/push하지 않습니다. 기존 원자료·cache·results 제외 정책을 유지합니다. 학습 상태는 GitHub에 올리지 않고 다음 이동 패키지로 옮깁니다.

## 11. 월요일 다른 PC로 이동하여 이어서 실행

### 출발 PC

실행이 끝나거나 Ctrl+C로 정상 종료된 후, 충분한 공간이 있는 이동용 위치를 선택합니다. 아래 `E:`는 예시이며 실제 외장 디스크 경로로 바꿉니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action PackTransfer -Destination 'E:\JEET_MOVE'
```

출력된 이동 ZIP에는 현재 선택한 run 전체와 준비 캐시, best/last checkpoint, 예측 은행, 고정 계약/포인터, 해당 Shape/Smoke 증거, 코드·설정이 포함됩니다. `.venv`, `.git`, raw inputs, 다른 run/VEA 자료는 제외됩니다. 원자료 ZIP을 다시 올리거나 준비를 재생성할 필요 없이 동일 캐시를 이어서 사용할 수 있습니다. ZIP이 클 수 있으므로 채팅 첨부 대신 외장 디스크/직접 파일 복사로 옮깁니다.

출력된 실제 파일명으로 검증합니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action VerifyTransfer -Bundle 'E:\JEET_MOVE\실제로_출력된_이동파일.zip'
```

### 도착 PC

GitHub에 코드가 Push되어 있는 상태라면, 새 EWELD 폴더가 없는 PC에서 다음 순서로 준비합니다.

```powershell
git clone https://github.com/cute0prog/jeet-eweld.git D:\jeet_eweld
Set-Location 'D:\jeet_eweld'
.\tools\JEET.ps1 -Action GitSetup
.\tools\JEET.ps1 -Action CreateEnv
```

이미 `D:\jeet_eweld` 저장소가 있으면 새 clone을 그 안에 덮어쓰지 않습니다. 기존 변경을 Save한 뒤 기존 Pull helper로 소스를 맞춥니다. 필요한 Python3.10/GPU driver 설치는 해당 PC의 환경 준비 범위이며 이 실행기는 다른 프로젝트 환경을 선택하지 않습니다. VEA 환경을 EWELD 환경 대신 사용하지 않습니다.

이동 ZIP을 지정하여 검증 후 복원합니다. `RestoreTransfer`는 현재 root에만 복원하며 내부에서 lock을 얻습니다.

```powershell
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action VerifyTransfer -Bundle 'E:\JEET_MOVE\실제로_출력된_이동파일.zip' -Destination 'D:\jeet_eweld'
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action RestoreTransfer -Bundle 'E:\JEET_MOVE\실제로_출력된_이동파일.zip'
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Status
.\eweld\scripts\15_FORECAST_K3_8MODEL.ps1 -Action Resume
```

복원은 동일한 기존 파일을 확인하여 재사용하고 빠진 파일만 추가합니다. 같은 경로에 다른 내용이 있으면 변경 전에 중단하고 충돌을 보고합니다. 이미 진행한 다른 run 포인터나 다른 소스를 강제로 바꾸지 않습니다. 중단된 복원은 같은 ZIP으로 반복할 수 있습니다. Python 가상환경과 실제 GPU 관측은 도착 PC에서 새로 확인합니다.

재사용 identity는 절대경로·GPU 모델명·wall time 대신 데이터/키/order, 코드, package version, 구체 설정 및 가중치 bytes를 묶습니다. 같은 runtime에서 하드웨어가 달라져도 저장된 전체 상태를 이을 수 있으나 미래 연산까지 bitwise 동일하다고 주장하지 않습니다. 패키지 버전·device 정책·과학적 입력이 달라지면 동일 재개로 통과시키지 않습니다.

VEA와 EWELD는 서로 다른 root/repository/environment를 유지합니다. 이 도구는 기존 공통 GPU mutex에 참여하지만 외부 프로그램이나 해당 mutex를 사용하지 않는 VEA 실행까지 강제로 차단할 수는 없습니다. 같은 GPU의 두 학습은 사용자가 순차 예약합니다.

## 12. 일정과 범위

12월7–9일 실험, 10일 검토·정리, 11일 제출을 1차 목표로 기록합니다. 시간이 더 필요하면 13일까지 실험하고 14일 제출하는 대안을 유지합니다. 실측 시간과 미완료 경로로 판단하며 240이라는 작업 개수가 특정 종료 시간을 보장하지는 않습니다.

이 패키지는 EWELD K3 외부 검증의 실행 준비와 결과 관리까지 담당합니다. K5 추가 예측, 세 군집 기법의 forecasting robustness 입증, VEA 설정 변경, 논문 본문·제목·기여 재작성은 포함하지 않습니다.

## 13. 근거 파일과 변경 추적

설치된 `eweld\configs\forecast_k3_8model_v1\authority`에 Master 결정 JSON, 실험 계약, 한국어 검토문과 전체 작업 지시서를 보관했습니다. 원 Stage07/Stage08 모델 builder·학습 worker·설정은 `jeet_forecast_v1\vendor\jeet_original`에 내용 변경 없이 보관하고 `ORIGINAL_SOURCE_MANIFEST.json`으로 대조합니다.

현재의 차이는 H504 공통 외부 조건, 고정 EWELD 업체 순서, approved-window/mask adapter, 보수적인 명시 batch 및4 CPU threads, 실제 데이터 digest를 묶은 재개·감사·이동 관리입니다. 원 모델 생성·native loss/validation·LR schedule·L2-SP penalty 의미는 source와 대조하고 실제 Shape/Smoke에서 확인합니다. 원 논문의 모델별 H336–840을 그대로 사용했다고 쓰지 않습니다.

L2-SP 정규화는 각 anchored parameter tensor의 평균 제곱 차이를 해당 anchor tensor의 평균 제곱 에너지+1e−8로 나눈 뒤 anchored tensor들에 대해 평균하는 원 정의입니다. 모든 파라미터의 전역 제곱합 비율로 바꾸지 않습니다. 원 샘플러의 고객별 shuffle epoch와 마지막 작은 고객 batch, step별 window counter seed를 유지하며 checkpoint에 sampler/data/order identity를 기록합니다.

원 B3 결과, K5 비교 결과, 옛 minimum20/pending 기록을 새 결정처럼 수정하지 않습니다. 새 Master 결정은 새 계약에 반영합니다. 최종 결과표와 실행 audit가 모두 준비된 뒤 main 채팅에서 결과와 한계를 검토할 수 있도록 반환 ZIP을 전달합니다.
