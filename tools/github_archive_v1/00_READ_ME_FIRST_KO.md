# EWELD 실험 소스·중요 결과 GitHub 업로드

기준일: 2026-12-06, Asia/Seoul  
대상 저장소: **https://github.com/cute0prog/jeet-eweld**  
현재 PC 작업 루트: **D:\jeet_eweld**  
패키지: **JEET_EWELD_GITHUB_ARCHIVE_UPLOAD_V1.zip**

## 1. 바로 실행

ZIP을 다음 폴더에 풀어 `00_ARCHIVE_AND_PUSH.ps1`이 그 폴더 바로 아래에 있는지 확인하십시오.

```text
D:\tmp\JEET_EWELD_GITHUB_ARCHIVE_UPLOAD_V1
```

Windows PowerShell에서 아래 명령을 실행합니다.

```powershell
Set-Location 'D:\tmp\JEET_EWELD_GITHUB_ARCHIVE_UPLOAD_V1'
.\00_ARCHIVE_AND_PUSH.ps1
```

사용자가 요청한 업로드를 수행하는 명령입니다. 먼저 이 패키지의 도구·문서·검증 기록을 저장소의 `tools/github_archive_v1`에 추가하여 업로드 도구 자체도 소스로 보존합니다. 기존 PC의 저장소·실험 결과를 확인하고, 중요 결과를 별도 기록 폴더에 수집한 뒤 소스 변경과 함께 commit하고 GitHub로 push합니다. 마지막으로 원격 branch의 commit이 이번 로컬 commit과 같은지 확인합니다. 별도 설치 명령이나 Python 명령 입력은 필요하지 않습니다.

도구 사본은 새 파일 추가와 동일 파일 재사용으로 설치합니다. 목적지에 내용이 다른 기존 파일이 있으면 복사 전에 중단하며 원래 파일을 덮어쓰지 않습니다. 기존 `09_GIT.ps1`과 실험 실행 도구는 그대로 보존합니다.

Git Credential Manager가 브라우저 로그인 창을 열면 그 창에서 GitHub 로그인을 완료하십시오. 비밀번호나 access token을 채팅·스크립트·보고서에 붙여 넣지 않습니다. 이미 Git 로그인이 되어 있으면 기존 인증을 사용합니다.

**업로드 완료 기준은 Python 보고서의 `UPLOAD_VERIFIED`와 일치하는 원격 commit입니다.** 로컬 commit 생성, ZIP 생성, PowerShell 정상 종료만으로 원격 업로드가 확인된 것은 아닙니다.

이 패키지 작성 환경에서는 사용자의 `D:\jeet_eweld`를 직접 읽거나 실제 GitHub push를 수행하지 않았습니다. 실제 업로드와 원격 확인은 위 명령이 사용자 PC에서 수행합니다.

## 2. 명령별 역할

| 파일 | 동작 |
|---|---|
| `00_ARCHIVE_AND_PUSH.ps1` | 중요 결과 수집 → 소스/결과 commit → push → 원격 commit 확인 |
| `01_PREVIEW.ps1` | 결과 기록과 업로드 계획 준비; commit/push 전 내용 확인용 |
| `02_PUSH_RETRY.ps1` | 같은 Publish 절차 재실행; 변경 없는 결과와 기존 commit 재사용 |
| `03_STATUS.ps1` | 현재 저장소·업로드 상태 확인 |
| `GITHUB_ARCHIVE.ps1` | 공통 실행기; 일반적으로 직접 호출할 필요 없음 |

바로 업로드하려면 첫 번째 명령 하나로 진행합니다. 업로드 전에 기록을 먼저 보고 싶을 때만 `01_PREVIEW.ps1`을 사용합니다. Preview는 결과 기록 폴더를 준비할 수 있지만 Git index·commit·원격 branch를 바꾸지 않습니다.

`Prepare`와 `Publish`는 위 도구 사본을 먼저 추가합니다. `Status`는 도구 설치 없이 현재 로컬 상태와 이전 업로드 기록을 확인합니다.

기본 Python은 기존 환경의 다음 실행 파일입니다.

```text
D:\jeet_eweld\eweld\.venv_paper310\Scripts\python.exe
```

도구는 Python 표준 라이브러리를 사용합니다. 새로운 패키지를 설치하거나 기존 학습 환경을 업그레이드하지 않습니다. 작업 루트나 Python 위치가 다른 PC에서는 다음처럼 명시할 수 있습니다.

```powershell
.\00_ARCHIVE_AND_PUSH.ps1 -Root 'E:\jeet_eweld' -Python 'E:\envs\eweld310\Scripts\python.exe'
```

커밋 설명도 지정할 수 있습니다.

```powershell
.\00_ARCHIVE_AND_PUSH.ps1 -Message 'Archive EWELD K3 K5 and size-factor analysis 20261206'
```

첫 실행 후에는 압축을 푼 임시 폴더 대신 저장소에 보존된 도구를 사용할 수 있습니다.

```powershell
Set-Location 'D:\jeet_eweld'
.\tools\github_archive_v1\00_ARCHIVE_AND_PUSH.ps1
```

다른 루트에서 사용하는 경우에는 저장소 안의 사본에도 `-Root`를 명시하십시오.

```powershell
Set-Location 'E:\jeet_eweld'
.\tools\github_archive_v1\00_ARCHIVE_AND_PUSH.ps1 -Root 'E:\jeet_eweld'
```

## 3. GitHub에서 관리하는 소스

현재 `D:\jeet_eweld`의 실제 파일을 기준으로 소스 변경을 수집합니다. 주요 관리 범위는 다음과 같습니다.

- `tools/`
- `eweld/code/`
- `eweld/configs/`
- `eweld/scripts/`
- `eweld/tests/`
- `eweld/environment/`의 환경 정의 자료
- `eweld/docs/`
- 저장소 루트의 README·LICENSE·`.gitignore`·`.gitattributes` 등 허용된 관리 파일

기존 `09_GIT.ps1`을 교체하지 않습니다. 이번 도구는 실제 업로드 파일을 명시적으로 선정하여, `eweld/cache`, `eweld/inputs`, `eweld/results` 같은 제외 폴더를 그대로 `git add`에 넘기면서 발생했던 오류를 피합니다.

**앞으로 소스와 중요 결과를 함께 GitHub에 올릴 때에는 이번 독립 업로드 도구를 사용하십시오.** 기존 `09_GIT.ps1`의 허용 규칙은 압축된 결과 기록을 거부할 수 있으며, 이번 패키지는 그 기존 스크립트를 수정하지 않습니다.

원시 inputs, hourly/preparation cache, 가상환경, checkpoint, NPZ 예측 배열, 대형 반환/이전 ZIP은 원래 위치에 보존합니다. 중요한 실험 결과는 아래의 별도 기록 폴더에 필요한 지표와 audit·계약·출처를 복사하여 GitHub에서 관리합니다.

## 4. 중요 결과 기록의 구조

중요 결과는 다음 위치에 생성됩니다.

```text
D:\jeet_eweld\eweld\docs\experiment_records
```

내용에 따른 고유 snapshot 폴더를 만들며, 그 안에 원본 파일의 경로·크기·SHA256, 결과 수용 상태, 포함/제외 범위와 실제 사본을 기록합니다.

| 위치 | 의미 |
|---|---|
| `experiment_records/LATEST.json` | 이번 결과 snapshot 참조 |
| `experiment_records/.gitattributes` | 수집 증거 파일의 바이트 보존 규칙 |
| `snapshot_<contenthash20>/INDEX.json` | 실험별 원 run, 상태, 수집 범위 |
| `snapshot_<contenthash20>/MANIFEST.json` | 수집 파일과 원 파일의 identity·압축/분할 연결 |
| `snapshot_<contenthash20>/SOURCE_FILES.json` | 같은 시점 소스 파일의 경로·크기·SHA256 |
| `snapshot_<contenthash20>/README_KO.md` | snapshot 내용과 보존 범위 |
| snapshot의 K3·K5·NOFIT_SIZE1 하위 자료 | 계약·요약 지표·고객별 지표·월별 결과·audit 등 |

동일한 소스와 원 결과를 다시 수집하면 같은 내용의 snapshot을 재사용합니다. snapshot identity에는 Git HEAD나 새 실행 시각을 넣지 않아, commit 이후 재시도만으로 중복 snapshot을 만들지 않습니다. 기존 snapshot을 새 실험 결과로 덮어쓰지 않습니다. 다른 소스나 결과가 추가되면 별도의 내용 identity를 갖는 기록으로 남습니다.

### 필수 완료 결과

K3와 K5는 승인된 production run 경로를 사용합니다. technical smoke나 과거 PARTIAL run을 완료 결과로 자동 대체하지 않습니다.

| 결과 | 승인 run |
|---|---|
| K3 | `eweld/results/forecast_k3_8model_v1/runs/main_v1_826ed2c65a037a1f92bd7021` |
| K5 | `eweld/results/forecast_spectral_k5_v1/runs/main_v1_0afc08a3ce69144de1669435` |

원 run의 완료 상태, 실행 audit, 평가 manifest와 실제 파일 해시를 확인합니다. size-factor 무학습 결과 namespace가 존재하면 `LATEST`가 가리키는 완료 run의 audit와 필수 평가 표도 확인합니다. namespace가 없을 때에는 `NOFIT_NOT_PRESENT`를 명시하여, 무학습 결과까지 업로드했다고 표시하지 않습니다.

현재 PC에 있으면 군집 비교의 완료 결과, sMAPE 진단 완료 결과, 전처리 identity·membership metadata도 상태를 확인해 함께 기록합니다. 원시 전력값이나 W168 프로필 배열을 소스 업로드에 섞지 않습니다. 실제 발견/수집 여부는 `INDEX.json`에 기록됩니다.

### 큰 표의 보존

필수 큰 CSV는 무손실 gzip으로 보존합니다. 도구의 파일당 상한은 45 MiB이며, 압축 파일도 이보다 크면 원 파일의 byte 구간을 나누어 각각 gzip으로 저장하고 재결합 순서와 해시를 manifest에 기록합니다. 필수 지표가 크다는 이유로 조용히 빠지지 않도록 했습니다.

이 결과 기록은 논문 결과와 계산 출처를 검토하는 데 필요한 증거입니다. 원시 데이터·체크포인트·전체 예측 배열이 포함된 학습 재개용 백업은 별도로 유지해야 합니다. 기존 `PackTransfer` 파일의 역할도 그대로 유지됩니다.

## 5. Git 처리와 원격 확인

원격 `origin`의 fetch/push 대상이 **cute0prog/jeet-eweld**인지 검사합니다. 사용자의 remote를 다른 주소로 바꾸거나 새 저장소를 생성하지 않습니다. 현재 이름 있는 branch를 사용하며, 지금까지 사용한 구성이 유지되어 있으면 `main`입니다.

기존 Git 사용자 이름·이메일을 사용합니다. 설정이 없으면 원인을 표시하고 중단하므로, 그 경우 저장소의 Git identity를 설정한 뒤 같은 명령을 다시 실행합니다. 전역 Git 설정이나 인증 정보를 이 도구가 임의로 바꾸지 않습니다.

Git index에 이번 EWELD 업로드 범위 밖의 파일이 미리 stage되어 있으면 다른 작업을 함께 commit하지 않고 중단합니다. `reset`, `clean`, 강제 push, 자동 pull/rebase는 실행하지 않습니다. 원격 branch가 앞서 있거나 이력이 갈라져 있으면 현재 자료와 로컬 commit을 보존하고 충돌 상황을 보고합니다.

주요 결과 상태는 다음과 같이 구분합니다.

| 표시 | 의미·다음 동작 |
|---|---|
| `UPLOAD_VERIFIED` | push한 로컬 commit과 원격 branch commit 일치를 확인함 |
| `UPLOAD_VERIFIED_REPORTING_FAILED` | 원격 업로드 일치는 확인했으나 이후 로컬 보고서 작성에 문제가 발생함; upload_verified=true와 원격 commit을 보존하며 보고 오류를 따로 확인 |
| `LOCAL_COMMIT_SAVED_PUSH_FAILED` | 로컬 commit은 보존됨; 네트워크·인증 문제를 해결한 뒤 `02_PUSH_RETRY.ps1` 실행 |
| `VERIFICATION_PENDING` | push 후 원격 확인을 완료하지 못함; 상태 확인/재시도 전에 업로드 실패로 단정하지 않음 |
| 입력·audit·manifest 불일치 | 보고서에 표시된 원본 경로와 이유를 확인; 학습이나 원 결과를 자동 변경하지 않음 |
| 원격 이력 충돌 | 생성된 보고서를 전달해 현재 branch 관계를 확인한 후 정리 |

같은 내용으로 재실행할 때 빈 추가 commit을 만들지 않습니다. 재시도에서도 현재 자료와 원격 상태를 다시 확인합니다.

## 6. 로그와 결과 회수

Python의 작업 보고서는 아래에 생성됩니다.

```text
D:\jeet_eweld\.local\logs\github_archive_v1\<UTC_uuid>\REPORT.json
D:\jeet_eweld\.local\logs\github_archive_v1\<UTC_uuid>\CONSOLE.txt
```

별도 증거 ZIP 이름은 다음 형식입니다.

```text
JEET_EWELD_GITHUB_UPLOAD_REPORT_<UTC_uuid>.zip
```

PowerShell 자체 로그는 `.local/logs/github_archive_launcher_<UTC_uuid>`에 남습니다. Python이 시작되기 전 오류가 발생해도 가능한 경우 런처 진단 ZIP을 생성합니다. 실행 중인 파일 점검 프로그램의 일시적인 접근 거부는 제한 횟수만 재시도합니다.

실패가 나면 콘솔의 **Python 보고서 ZIP**을 우선 전달하십시오. push·인증 실패의 실제 Git 출력은 PowerShell의 콘솔 로그에 들어 있으므로 그 경우 **Launcher evidence ZIP도 함께** 전달하면 원인을 확인하기 쉽습니다. Python 시작 전 실패라면 Launcher evidence ZIP을 전달하면 됩니다. 비정상 종료 코드가 이후 보고서 작성 성공으로 0으로 바뀌지 않도록 원래 상태를 보존합니다.

## 7. 현재 검증 범위

PowerShell의 CLI 인자·명령 연결·즉시 exit 보존·manifest 검사·경로/환경 복원·진단 회수에 대한 정적 검사 9개를 통과했습니다. 실제 Windows PowerShell native 실행과 사용자의 GitHub 원격 업로드는 작성 환경에서 수행하지 않았습니다.

패키지 실행 시 사용자 PC의 native PowerShell parser로 진입 스크립트를 검사하고, 패키지 파일별 manifest SHA를 확인한 뒤 Python을 시작합니다. Python 측 실제 Git fixture와 수집/보고서 검증 결과는 동봉된 기술 검증 기록을 참고하십시오.

새 모델 학습·추론·GPU 프로세스 검사는 수행하지 않습니다. 동일 업로드 작업끼리의 동시 쓰기만 도구의 작업 잠금으로 방지합니다. 업로드가 완료되면 GitHub 저장소의 해당 branch에서 소스와 `eweld/docs/experiment_records`를 함께 확인할 수 있습니다.
