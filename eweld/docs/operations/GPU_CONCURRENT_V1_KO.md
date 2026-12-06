# EWELD GPU 병행 실행 도구 V1

작성일: 2026-12-05 (한국 시간)

## 적용 결과

현재 8모델 예측 실행에서 다른 프로젝트의 GPU 사용 여부에 따라 시작을 막는 기능을 사용하지 않는다. 사용자가 요청한 EWELD와 VEA의 병행 실행을 허용한다.

새 진입점은 `eweld/scripts/16_FORECAST_CONCURRENT.ps1`이다. 모든 기존 8모델 실행 액션과 인자를 그대로 전달한다. 기존 15번 실행기는 보존된다. 이후 학습과 재개에는 16번을 사용한다.

새 실행기는 다른 GPU 프로세스를 조회하지 않고, 프로젝트 사이의 공통 GPU mutex를 취득하거나 대기하지 않으며, `.local/GPU_LEASE.json`을 생성·삭제하지 않는다. CUDA 장치의 사용 가능 여부와 실제 학습 중 메모리·시간 관측은 원래 학습 코드의 기능으로 유지한다.

같은 `D:\jeet_eweld` 결과 폴더에 두 EWELD 실행기가 동시에 쓰는 것은 기존 workspace lock으로 계속 방지한다. 이 잠금은 별도 `D:\jeet_vea` 폴더에서 실행하는 VEA 작업과 공유하지 않는다.

## 기존 학습 80개 보존

수신 결과의 실행 식별값:

`826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94`

수신 결과의 실행 폴더:

`eweld/results/forecast_k3_8model_v1/runs/main_v1_826ed2c65a037a1f92bd7021`

원래 Python 실행기와 공통 모듈은 이미 고정된 소스 식별값에 포함된다. 이 파일들을 직접 수정하면 기존 `main_v1` 계약과 충돌한다. 따라서 이번 패키지는 기존 파일을 수정하는 대신 외부 실행 어댑터를 추가한다.

어댑터는 확인된 원본 CLI의 SHA256을 검사하고 해당 프로세스에서 GPU lease 진입점 하나만 병행 허용 정책으로 연결한다. 학습·예측·보정·평가 함수, `source_manifest`, 실험 식별값, checkpoint 검증, 데이터 검사, workspace lock은 원래 코드를 사용한다. 호출이 끝나면 메모리의 함수 연결도 복원한다.

새 정책은 실제 GPU lease 취득으로 기록하지 않는다. 원래 CLI가 실행 폴더의 `gpu_leases/LEASE_*.json`에 쓰는 기록에 독점 GPU lease 미취득, 외부 프로세스 미조회, 요청된 병행 정책, 어댑터/PowerShell 원문과 SHA256을 명시한다. 디렉터리 이름은 기존 CLI 형식이며, 기록 내용은 병행 허용임을 나타낸다. 해당 JSON은 후속 결과 ZIP에 포함되어 검토할 수 있다.

현재 완료된 학습은 재개 시 기존 코드가 파일과 식별값을 확인하여 재사용한다. 이번 도구는 모든 모델 파일을 별도로 복사하거나 새 실험으로 등록하지 않는다. 실제 checkpoint와 예측 배열은 사용자 PC에 그대로 있어야 한다.

## 설치

ZIP을 `D:\tmp\JEET_EWELD_GPU_CONCURRENT_V1`에 풀고 실행한다.

```powershell
Set-Location 'D:\tmp\JEET_EWELD_GPU_CONCURRENT_V1'
.\00_INSTALL.ps1
```

설치기는 새 파일만 추가한다. 같은 내용이 이미 있으면 재사용하며, 같은 이름의 다른 파일이 있으면 내용을 덮어쓰지 않고 알려준다. 원본 데이터, 준비 cache, 완료된 학습, 가상환경, Git 이력은 변경하지 않는다. 설치 단계에서는 학습을 시작하지 않는다.

현재 EWELD 작업이 실행 중이면 같은 작업폴더 잠금이 해제된 뒤 설치한다. 사용자 로그처럼 프롬프트로 돌아온 상태에서는 다음 명령으로 진행할 수 있다. VEA 작업은 별도 폴더에서 실행한다.

## 남은 작업 한 번에 진행

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\16_FORECAST_CONCURRENT.ps1 -Action Resume
```

`main_v1`의 3개 seed 전체 계획을 확인하고 완료된 seed 42의 80개 학습/DEV 예측을 재사용한다. 이어서 seed 123·777의 남은 160개 학습/DEV 예측, DEV 기반 보정, 2021 TEST 예측과 평가, 실행 audit 및 결과 ZIP 생성을 수행한다.

단계별로 진행하려는 경우에는 다음 순서도 가능하다. 위 Resume를 실행하는 경우에는 아래 명령을 따로 실행할 필요가 없다.

```powershell
.\eweld\scripts\16_FORECAST_CONCURRENT.ps1 -Action TrainDev -Seeds '123,777'
.\eweld\scripts\16_FORECAST_CONCURRENT.ps1 -Action Calibrate
.\eweld\scripts\16_FORECAST_CONCURRENT.ps1 -Action Evaluate
```

상태 조회:

```powershell
.\eweld\scripts\16_FORECAST_CONCURRENT.ps1 -Action Status
```

예기치 않은 중단 뒤에도 같은 `-Action Resume`를 사용한다. 완료 여부를 거짓으로 처리하지 않으며, 재개할 수 있는 checkpoint는 기존 검증 절차를 따른다.

## 종료 코드와 결과 해석

| 종료 코드 | 의미 |
|---|---|
| 0 | 요청한 단계 완료. 전체 실험 완료 여부는 실행 상태/audit에서 확인 |
| 2 | 전체 계획 미완료(PARTIAL). 요청한 일부 seed만 끝난 경우와 개별 실패가 있는 경우를 보고서에서 구분 |
| 1 | 실행 오류 |
| 130 | 사용자 중단 |

새 PowerShell 실행기는 코드 2를 그대로 전달하되, 이를 예외로 재포장하거나 `LAUNCH_FAILURE` ZIP으로 표시하지 않는다. 부분 실행을 완료 성공으로 바꾸는 것은 아니다.

반환 위치:

`D:\jeet_eweld\eweld\results\forecast_k3_8model_v1\returns`

`artifact_integrity_status=PASS`는 ZIP 무결성이다. 논문 실험 완료나 통계적 결론을 뜻하지 않는다. 최종 판단은 `RUN_STATUS.json`, 64개 평가 행, `EXECUTION_AUDIT.json`과 함께 한다.

## 병행 실행 시 audit 해석

병행 허용 정책을 기록했다고 실제 VEA 동시 실행이 검증된 것은 아니다. 어댑터는 다른 프로세스를 조회하지 않으므로 VEA 실행 여부를 자동으로 확인하지 않는다. VEA 도구가 자체 GPU 차단 정책을 가지고 있는지는 해당 도구에서 따로 적용할 사항이다.

병행 실행 중 학습 시간에는 GPU/CPU 자원 경쟁이 반영될 수 있다. 기존 단독 실행 시간과 함께 사용하여 모델 간 순수 연산속도 차이를 주장하지 않는다. 학습 조건, seed, 모델별 max step, 배치, 데이터 분할과 보정 규칙은 기존 고정 계약을 유지한다. 메모리가 부족해 실제 학습이 실패하면 기존 방식으로 실패를 남기며 자동으로 배치나 모델 조건을 바꾸지 않는다.

## 다른 PC로 이어가기

기존 `PackTransfer`/`VerifyTransfer`/`RestoreTransfer` 액션을 16번 실행기에서도 동일하게 사용할 수 있다. 기존 전체 전송 기능이 `eweld/scripts`를 포함하므로 새 어댑터와 PowerShell 파일도 전송 대상이다. 원본 데이터와 가상환경은 기존 전송 계약을 따른다.

Git Save/Push는 자동 수행하지 않는다. 기존 저장 도구로 새 실행기와 이 문서를 커밋할 수 있다.
