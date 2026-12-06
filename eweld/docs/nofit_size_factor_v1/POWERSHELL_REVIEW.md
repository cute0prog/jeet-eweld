# EWELD size-factor no-fit PowerShell 검토

기준일: 2026-12-06 (Asia/Seoul)

## 구현한 인터페이스

설치 패키지의 진입점은 다음과 같다.

| 파일 | 역할 |
|---|---|
| `00_INSTALL.ps1` | 기존 workspace에 새 분석 namespace만 추가 설치 |
| `00_INSTALL_AND_CHECK.ps1` | 설치 성공 시 Check 호출; 학습/Run 자동 실행 없음 |
| `01_CHECK.ps1` | 원 run·계수·예측 파일의 검사 |
| `02_RUN.ps1` | 저장 예측의 단일 size-factor 절제 실행 |
| `03_RESUME.ps1` | 기존 분석의 완료 단위를 재사용하여 재개 |
| `04_COLLECT.ps1` | 결과와 실패 기록 수집 |
| `05_PACK_TRANSFER.ps1` | Python CLI의 PackTransfer 동작 호출 |
| `06_RESTORE_TRANSFER.ps1` | manifest와 전체 incoming payload를 먼저 검사하고 add-only 복원 |

설치된 진입점은 `eweld/scripts/SIZE_FACTOR_NOFIT.ps1`이며,
`-Action Check|Run|Resume|Collect|PackTransfer`를 받는다.

Python 호출은 문자열 조합이나 `Invoke-Expression` 없이 인자 배열로 전달한다.

```text
python -B -u -m jeet_size_nofit_v1.cli
  --root <resolved workspace>
  --action <Check|Run|Resume|Collect|PackTransfer>
  --authority <root>/eweld/configs/nofit_size_factor_v1/authority
  [--destination <transfer destination>]
```

이것은 구현 검토를 위한 표기이며, 사용자는 PowerShell 진입점을 실행하면 된다.

## 경로와 원 결과 보존

- 패키지 wrapper의 기본 Root는 사용자 지정 경로인 `D:\jeet_eweld`다.
- 모든 wrapper는 `-Root`를 받아 다른 드라이브/컴퓨터의 경로를 지정할 수 있다.
- 설치된 진입점은 Root를 생략하면 자신의 `eweld/scripts` 위치에서 저장소 루트를 계산한다.
- Python 기본값은 `<Root>\eweld\.venv_paper310\Scripts\python.exe`다. `-Python`으로 기존 환경의 다른 위치를 지정할 수 있다.
- 경로는 literal path와 .NET 경로 API로 처리하므로 공백이 있어도 shell 재해석을 하지 않는다.
- 기존 K3/K5 source·config·run·inputs·환경을 이동·교체·삭제하지 않는다.
- `.git` 수정, Git commit/push, package 설치 또는 가상환경 업그레이드가 없다.

설치 payload의 허용 범위는 다음 새 namespace로 제한했다.

```text
eweld/code/jeet_size_nofit_v1/
eweld/configs/nofit_size_factor_v1/
eweld/tests/nofit_size_factor_v1/
eweld/docs/nofit_size_factor_v1/
eweld/scripts/SIZE_FACTOR_NOFIT.ps1
eweld/scripts/SIZE_FACTOR_NOFIT_COMMON.ps1
```

## 설치 실패와 재실행

설치 전 `PAYLOAD_MANIFEST.json`의 모든 파일 크기·SHA256 및 실제 payload 파일 목록을 확인한다.
모든 기존 목적지 파일에 대해서도 충돌 여부를 먼저 확인한 뒤 첫 파일을 복사한다.
이미 같은 파일이 있으면 동일 해시를 확인하고 재사용한다. 다른 내용의 기존 파일이 있으면 덮어쓰지 않고 실패한다.

새 파일은 목적지와 같은 디렉터리의 고유 임시 파일로 복사·검증한 후 `File.Move`로 등록한다.
이 호출은 존재하는 목적지를 교체하지 않는다. `File.Replace`와 경로의 null backup 인자를 사용하지 않는다.
중간 실패 시 추가된 동일 파일을 다음 실행에서 재사용한다. 임의 rollback으로 기존 파일을 삭제하지 않는다.

파일 검사 프로그램의 일시적 접근 거부·공유 위반(Win32 5/32/33)에는 제한된 5회 재시도를 사용한다.
재시도 간 대기는 200/400/600/800ms이며, 반복이 끝나면 오류와 경로를 보존한다.

설치 잠금은 `.local/locks/nofit_size_factor_v1_install.lock` 하나의 file handle에 한정된다.
FileShare.None이므로 같은 분석 도구의 동시 설치를 막고, 프로세스 종료 시 OS가 해제한다.
다른 프로젝트의 학습이나 GPU 사용을 제한하는 잠금이 아니다.

## 종료 코드와 로그

각 native Python 실행 직전에 이전 `LASTEXITCODE`를 무효화하고 실행 직후 값을 캡처한다.
PowerShell 5.1의 native stderr 경고는 콘솔 로그에 기록하며, 경고가 있다는 이유만으로 Python의 성공 종료를 실패로 바꾸지 않는다.
프로세스 시작 실패와 exit code 누락은 별도 실패로 처리한다.

Python의 nonzero code는 후속 evidence 작업이 실패해도 유지한다. 진단 ZIP 작성 실패가 성공을 가리는 경우는 exit=1로 표시한다.
최종 CLI가 실패/부분 결과 수집을 담당하며, 런처가 별도의 Collect를 다시 호출해 중복 export하지 않는다.

런처의 JSON 및 실패 evidence ZIP은 `<Root>/.local/logs/nofit_size_factor_<time>_<id>`에 저장한다.
Root 또는 helper를 읽기 전 실패하면 OS 임시 디렉터리에 bootstrap summary를 보존한다.
Bootstrap 실패도 ZIP을 만들며, 원 workspace의 로그 경로에 쓸 수 없으면 별도 OS 임시 경로에 fallback evidence ZIP을 시도한다.
Installer는 성공·실패 모두 진단 evidence ZIP을 남긴다. 이 ZIP과 Python의 실제 분석 결과 ZIP은 구분해 표시한다.

## CPU 실행과 환경

GPU PID·`nvidia-smi`·다른 프로그램 프로세스를 검사하는 코드가 없다.
다른 프로젝트 GPU mutex를 사용하지 않는다. 동일 분석 결과 폴더의 쓰기 잠금은 Python 도구가 담당한다.
기존 `PYTHONPATH`는 보존하면서 설치된 `eweld/code`를 앞에 추가한다.
UTF-8와 NumPy 계열 CPU thread 환경변수는 자식 Python에 전달하고 종료 시 원래 값으로 돌린다.
계산 코드가 저장 예측만 읽으며 Torch/모델 forward를 실행하지 않는지는 Python 검증의 별도 항목이다.

## 전송 복원

`06_RESTORE_TRANSFER.ps1`은 독립 실행이 가능하며 transfer ZIP에 같은 내용의 `RESTORE_TRANSFER.ps1`로 들어간다.
필수 `-Archive`와 선택 `-Root`를 받는다. Python 환경이 아직 없어도 archive를 검사·복사할 수 있지만 이후 Check/Resume에는 호환 환경이 필요하다.

ZIP64를 지원하는 .NET ZipArchive와 stream SHA256을 사용한다. 배열을 전체 메모리로 읽지 않는다.
모든 manifest payload의 경로·entry set·크기·hash 및 기존 목적지의 충돌을 확인한 후 첫 payload 복사를 시작한다.
원본 source는 명시된 Python namespace의 `.py`를 허용한다. 비-Python source 예외는
`jeet_forecast_v1` 및 `jeet_forecast_k5_v1` 각각의 `vendor/jeet_original/config/` 아래
`stage07_adaptive_global.json`, `stage08_adaptation_shrinkage.json`, 정확히 4개만 허용한다.
원본 2개 forecast config의 `ORIGINAL_SOURCE_MANIFEST.json` 및 `authority/*.json`과 신규 분석 docs도 허용한다.
원 K3/K5 run은 승인된 두 정확한 run 경로만 허용한다.
Raw inputs, 가상환경, Git, checkpoint 확장자 `.pt/.pth/.ckpt`, 결과 returns/transfers와 `.lock`은 제외한다.

복원은 Python과 같은 `eweld/results/nofit_size_factor_v1/.writer.lock`을 `FileShare.None`으로 연다.
이 공유 파일을 통해 다른 no-fit 분석 writer와 동시 쓰기를 막는다. GPU/VEA와는 관계가 없다.
잠금을 잡은 후 모든 목적지 충돌을 다시 한 번 확인하고 파일별 고유 임시 파일에서 검증 후 add-only 등록한다.
기존의 다른 내용 파일을 발견하면 교체하지 않는다. 실패/성공 모두 OS 임시 디렉터리에 복원 evidence ZIP을 남긴다.

복원 명령 예:

```powershell
.\06_RESTORE_TRANSFER.ps1 -Archive 'E:\JEET_TRANSFER\actual_transfer.zip' -Root 'D:\jeet_eweld'
```

복원 후 설치된 `SIZE_FACTOR_NOFIT.ps1 -Action Check`를 실행한다. 복원 과정 자체는 분석·모델 실행을 시작하지 않는다.

## 검증 범위

현재 빌드 환경은 Linux이며 `pwsh`/Windows PowerShell 실행기가 없다.
따라서 **Windows native parser 또는 실제 Windows 설치/실행을 완료했다고 주장하지 않는다.**

`tests/test_powershell_static.py`는 진입점·CLI 인자·충돌 선검사 순서·원본 교체 명령 부재·GPU gate 부재·종료 코드 처리·경로 이동성을 정적으로 검사한다.
실제 Windows에서는 `00_INSTALL.ps1`이 payload를 복사하기 전에 모든 패키지 PowerShell 파일을 native parser로 검사한다.
설치된 런처도 Python을 시작하기 전에 자신과 공통 helper를 native parser로 검사한다.
이 parser PASS는 소스 문법 검사이며, 실제 pointwise 캐시의 존재·수치 정확성·전체 평가 완료는 별도 Python Check/Run 결과로 확인한다.

빌드 환경에서 `python package/tests/test_powershell_static.py`에 해당하는 직접 실행으로 9개 정적 계약 검사를 수행했고 모두 PASS였다.
실제 K3/K5 계약의 source 47개 및 원 config metadata 10개를 복원 허용 범위와 대조하며,
비-Python source가 위 4개뿐인 점과 임의 추가 JSON은 예외에 포함되지 않는 점도 검사했다.
이 결과를 native Windows parser/installer 실행 PASS로 바꾸어 표시하지 않는다.

## 사용자 실행 예

```powershell
Set-Location 'D:\tmp\JEET_R1_EWELD_SIZE_FACTOR_ABLATION_NOFIT_TOOLS_V1'
.\00_INSTALL_AND_CHECK.ps1 -Root 'D:\jeet_eweld'
```

Check가 정상 종료된 뒤:

```powershell
.\02_RUN.ps1 -Root 'D:\jeet_eweld'
```

중단된 경우 같은 패키지에서:

```powershell
.\03_RESUME.ps1 -Root 'D:\jeet_eweld'
```

설치된 진입점으로 실행할 때는 위치에서 Root를 추론할 수 있다.

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\SIZE_FACTOR_NOFIT.ps1 -Action Collect
```

사용자 PC에 있는 원 K3/K5 예측 없이 이 빌드 환경에서 새로운 절제 성능을 계산했다고 표시하지 않는다.
