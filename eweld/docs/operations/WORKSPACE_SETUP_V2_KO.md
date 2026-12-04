# EWELD 독립 작업공간 V2 — 폴더 구성과 실행 순서

작성 기준: 2026-12-04, Asia/Seoul. 사용자 최신 상태: `D:\jeet_eweld\inputs`에 원본 `EWELD` 폴더와 `EWELD.zip`만 복사됨. 이전 V1 도구 미적용.

## 1. 이번에 적용할 구성

저장소는 **`D:\jeet_eweld` 자체**이며 GitHub 원격은 **https://github.com/cute0prog/jeet-eweld.git** 이다. 내부에는 관리 도구 `tools`와 EWELD 프로젝트 `eweld`를 둔다. 첨부 V2 분리안의 경로를 그대로 사용한다.

| 위치 | 용도 | Git 관리 | 다른 PC에 전달 |
|---|---|---|---|
| `D:\jeet_eweld\tools` | 실행·환경·Git·인계 관리 진입점 | 예 | clone / Pull |
| `D:\jeet_eweld\eweld\code` | Python 구현과 보존 원형 소스 | 예 | clone / Pull |
| `D:\jeet_eweld\eweld\scripts` | 단계별 PowerShell 실행 파일 | 예 | clone / Pull |
| `D:\jeet_eweld\eweld\configs` | 작업공간·주말 실험 계획 설정 | 예 | clone / Pull |
| `D:\jeet_eweld\eweld\environment` | Python/패키지 버전 기준·설치 목록 | 예 | clone / Pull |
| `D:\jeet_eweld\eweld\docs\operations` | 사용법·점검 결과·후속 작업 계약 | 예 | clone / Pull |
| `D:\jeet_eweld\eweld\docs\directives` | 전달받은 분리안과 작업 지시서 원문 | 예 | clone / Pull |
| `D:\jeet_eweld\eweld\tests` | 소형 검증용 시험 코드 | 예 | clone / Pull |
| `D:\jeet_eweld\eweld\inputs` | 원본 `EWELD` 폴더와 `EWELD.zip` | 제외 | 파일 인계 Export / Import |
| `D:\jeet_eweld\eweld\cache` | 정규화 입력·시간 단위 자료·cohort·partition | 제외 | `Export -IncludePrepared` |
| `D:\jeet_eweld\eweld\results` | 단계별 보고서·반환 ZIP, 향후 실험 결과 | 제외 | 파일 인계 Export / Import |
| `D:\jeet_eweld\eweld\.venv_paper310` | 이 PC의 EWELD 전용 Python 환경 | 제외 | 대상 PC에서 재생성 |
| `D:\jeet_eweld\.local` | PC별 경로·환경 점검·설치 로그·실행 표식 | 제외 | 대상 PC에서 새로 기록 |
| `D:\jeet_eweld\.git` | EWELD 저장소의 Git 이력 | Git 내부 관리 | clone으로 생성 |

`environment`는 작은 버전 기준 파일이고, `.venv_paper310`는 실제 설치된 Python 패키지다. 둘을 구분한다. 가상환경은 절대 경로를 포함할 수 있으므로 다른 PC로 복사하지 않고 재생성한다.[W2]

### 현재 inputs를 어떻게 처리하는가

이번 설치기가 다음 폴더 위치를 한 번 정리한다.

- 현재: `D:\jeet_eweld\inputs\EWELD\Electricity Consumption\...`
- 설치 후: `D:\jeet_eweld\eweld\inputs\EWELD\Electricity Consumption\...`
- ZIP도 함께: `D:\jeet_eweld\eweld\inputs\EWELD.zip`

같은 D: 드라이브 안에서 `inputs` 디렉터리 이름/위치만 바꾼다. 원본 CSV를 다시 쓰거나 데이터 전체를 다시 복사하는 단계가 아니다. 전후 상대 경로·파일 수·크기를 점검하고 설치 로그에 남긴다. 후속 Inventory는 분석 대상 C 제조업 파일과 원본 ZIP 컨테이너의 SHA256을 확인한다. 펼쳐진 다른 산업·기상 자료까지 포함한 인계 파일 전체의 SHA256은 Export에서 기록한다. `inputs`와 `eweld\inputs`가 이미 둘 다 있으면 자동 병합하지 않고 기존 자료를 보존한 채 중단한다.

화면에 보이는 A·C 등 원본 분류와 하위 폴더 이름을 바꿀 필요가 없다. 준비 도구의 분석 대상은 기존 EWELD 계약에 따른 **C 제조업 전력량**이며, 다른 산업·기상·위치 원본은 그대로 보관한다.

기존 `D:\jeet`, `D:\jeet_vea`, 과거 C: 작업공간은 이번 설치 대상이 아니다. 새 프로그램도 VEA의 가상환경이나 `.local` 설정을 사용하지 않는다.

## 2. 설치 파일을 풀 위치

다운로드한 `JEET_EWELD_SEPARATE_WORKSPACE_V2_20261204.zip`을 `D:\tmp`에 풀어, 아래 파일이 보이도록 한다.

`D:\tmp\JEET_EWELD_SEPARATE_WORKSPACE_V2\00_INSTALL.ps1`

압축을 한 단계 더 감싸서 푼 경우에는 실제 `00_INSTALL.ps1`이 있는 폴더로 이동한다. 설치 ZIP을 `D:\jeet_eweld` 안에 풀지 않는다. 그곳에는 현재 원본 inputs가 있고, 설치기가 검증한 파일을 배치한다.

현재 PC에서는 Git clone을 먼저 실행하지 않는다. Git은 비어 있지 않은 폴더를 clone 대상으로 사용할 수 없으므로, 설치기가 별도의 고유 임시 폴더에 clone한 뒤 원격·Git 이력·파일 충돌을 확인하여 이 작업공간에 연결한다.[W1] 생성된 `D:\jeet_eweld_install_stage_...`는 설치 복구 자료이며 운영 중인 두 번째 저장소로 쓰지 않는다.

원격 URL은 사용자가 제공한 값으로 고정했다. 이 문서는 GitHub의 공개 범위, 현재 파일 유무, 실제 HEAD를 확인했다는 의미가 아니다. 실제 접근과 HEAD는 설치 시 기록된다.

## 3. 현재 PC에서 순서대로 실행

일반 Windows PowerShell을 열어 실행한다. 아래 작업은 Python 명령을 직접 입력하지 않아도 된다.

### 3.1 폴더와 EWELD 저장소 설치

```powershell
Set-Location 'D:\tmp\JEET_EWELD_SEPARATE_WORKSPACE_V2'
.\00_INSTALL.ps1
```

성공하면 `INSTALL COMPLETE`가 표시된다. 설치기는 원본 폴더 위치 정리, 실행 소스·설정·문서 배치, 원격 확인과 PC별 설치 로그 기록을 수행한다. GitHub 인증이 필요한 저장소이면 Git Credential Manager가 띄운 브라우저에서 본인 계정으로 로그인한다.[W3]

```powershell
Set-Location 'D:\jeet_eweld'
.\tools\JEET.ps1 -Action Status
```

여기서는 새 Git 저장소와 파일 상태를 확인한다. 새 저장소에 첫 commit이 없다는 메시지는 환경 설치 실패가 아니다. 첫 Save에서 commit을 만든다.

### 3.2 EWELD 전용 Python 환경 생성

```powershell
.\tools\JEET.ps1 -Action CreateEnv
```

기본 Python 3.10, 64bit를 찾아 아래 환경을 새로 만든다.

`D:\jeet_eweld\eweld\.venv_paper310\Scripts\python.exe`

기준은 Python 3.10.x(원 실험 성공 기록 3.10.10), torch 2.5.1+cu121, NeuralForecast 3.1.9, Lightning 2.5.6 및 제공된 freeze의 87개 정확 버전이다. 이 기준은 제공된 자료에서 가져온 **선언 기준**이다. 실제 EWELD 설치 버전·GPU 동작은 다음 Preflight에서 따로 확인한다.

Python Launcher가 없거나 기본 Python을 찾지 못하면 설치된 기본 Python 3.10의 실제 경로를 지정한다. 다음 경로는 형식 예시이므로 실제 경로로 바꾸어 사용한다.

```powershell
.\tools\JEET.ps1 -Action CreateEnv -BasePython 'C:\실제_Python310_설치폴더\python.exe'
```

VEA의 가상환경을 복사하거나 EWELD용으로 전환할 필요가 없다. 지정된 인터프리터에서 확인한 기본 Python은 환경 생성에만 이용하고, 패키지는 EWELD 전용 환경 안에 설치한다.

네트워크/패키지 설치가 중간에 끊긴 경우에는 로그를 먼저 확인한다. 이 도구가 생성한 미완료 환경이고 작업공간·기본 Python·잠금 파일의 해시가 동일한 경우에만 아래 명시적 복구 옵션을 사용할 수 있다. 출처가 다른 기존 환경은 자동 수정하지 않는다.

```powershell
.\tools\JEET.ps1 -Action CreateEnv -ResumeEnvironment
```

### 3.3 준비 단계 전체 실행

VEA 또는 다른 GPU 작업을 끝낸 후 실행한다.

```powershell
.\tools\JEET.ps1 -Action RunPrep
```

실행 순서는 환경 점검 → 소형 시험 → 원본 목록/해시 점검 → B2 원형 전처리/분할 → 8모델 생성 점검 → 준비 상태 기록 → 결과 ZIP 내보내기다. 오류가 발생하면 다음 과학 단계로 진행하지 않고 가능한 범위의 진단 자료를 반환한다.

개별 실행도 가능하다.

| 명령 | 목적 |
|---|---|
| `-Action Preflight` | 실제 Python·패키지·GPU 소형 연산 점검 |
| `-Action Selftest` | 임시 소형 자료를 사용한 자동 시험 |
| `-Action Prepare` | 원본 바이트/기존 캐시 정합성을 확인하고 전처리 |
| `-Action ModelProbe` | 실제 cohort 수에 맞춘 원형 8모델 생성/장치 배치 점검 |
| `-Action Report` | 원본 데이터를 제외한 작은 진단 결과 ZIP 생성 |
| `-Action Status` | Git 상태·경로·PC별 설정 존재 여부 확인 |

`ModelProbe`는 `Prepare`가 `PREPARATION_READY`여야 실행된다. 자료 수나 partition이 기존 계약과 맞지 않으면 `DATA_REVIEW_REQUIRED` 또는 `STRUCTURE_BLOCKED`를 유지하며 고객을 임의로 줄여 통과시키지 않는다.

### 3.4 결과 파일 확인

반환 ZIP은 아래에 생성된다.

`D:\jeet_eweld\eweld\results\returns\JEET_EWELD_SEPARATE_PREP_RESULT_*.zip`

이 ZIP에는 환경·원본 목록·cohort/partition·source identity·시험·생성 점검 보고서가 들어간다. 원본 CSV, 대형 시간 캐시, 학습 checkpoint를 담는 파일 인계 패키지와는 구분된다. 오류 시에는 마지막 콘솔과 이 반환 ZIP으로 실패한 단계와 실제 상태를 확인할 수 있다. 환경 생성 자체가 끝나지 않았다면 `.local\logs\environment_*`가 해당 단계의 로그다.

## 4. Git을 처음 사용할 때의 최소 절차

| 기능 | 의미 |
|---|---|
| Status | 현재 코드 변경 목록을 본다. |
| Save | 코드·설정·문서 변경에 로컬 commit, 즉 버전 번호를 만든다. |
| Push | 로컬 commit을 EWELD GitHub에 올린다. |
| Pull | 해당 GitHub의 최신 코드를 현재 PC에 반영한다. |
| Export / Import | Git에 올리지 않는 원본·캐시·결과 파일을 다른 PC로 전달/복원한다. |

처음 설치하고 준비를 확인한 다음 코드를 저장한다.

```powershell
.\tools\JEET.ps1 -Action Status
.\tools\JEET.ps1 -Action Save -Message 'Set up EWELD separate workspace V2'
.\tools\JEET.ps1 -Action Push
```

Git 작성자 이름/이메일이 없으면 Save가 이 저장소용 이름과 이메일을 묻는다. 비밀번호나 토큰을 묻는 항목이 아니다. 기존 설정이 있으면 사용하며 임의 신원을 만들지 않는다. Save는 로컬 저장이고 Push가 GitHub 업로드다.

큰 원본·cache·results·가상환경·PC 설정은 Git 제외 규칙과 Git 명령의 별도 검사로 제외한다. Push 대상은 EWELD 전용 원격이어야 한다. 이미 다른 코드 변경이나 원격 이력이 있으면 강제 Push나 이력 초기화를 하지 않고 문제를 표시한다.

추가 작업 후에도 같은 순서로 Save/Push한다. 다른 PC에서 시작할 때는 깨끗한 작업 상태에서 Pull한 뒤 수정한다. 양쪽 PC가 동시에 같은 코드를 바꾸어 이력이 갈라진 경우 자동 합치기 대신 충돌을 확인한다.

## 5. 월요일 사무실 PC로 넘기는 방법

### 개인 PC에서

작업이 쓰기를 마친 뒤 마지막 코드 Save/Push를 완료한다. 파일 인계 중에는 원본·캐시·결과를 수정하지 않는다.

```powershell
Set-Location 'D:\jeet_eweld'
.\tools\JEET.ps1 -Action Status
.\tools\JEET.ps1 -Action Export -Destination 'D:\JEET_TRANSFER\EWELD_20261204' -IncludePrepared
```

Export는 깨끗한 commit이 있는 EWELD 저장소만 허용한다. 해당 EWELD HEAD, 추적 중인 소스, 원본·결과와 선택한 캐시의 SHA256을 기록하고 생성한 인계 폴더를 검증한다. 원본에 ZIP과 펼친 폴더가 모두 있으면 둘 다 포함하므로 필요한 저장 공간을 감안한다. `.git`, `.local`, 가상환경과 VEA 파일은 이 인계 대상에 들어가지 않는다. 진단 ZIP에는 일부 `.local` 기록이 증거용으로 포함되지만, 다른 PC 환경 설정으로 복원하지 않는다.

`D:\JEET_TRANSFER\EWELD_20261204` 폴더 전체를 외장 디스크 등으로 사무실 PC에 전달한다. Export 이후 코드가 바뀌면 새 commit에 맞춘 새 인계 폴더를 만든다. VEA HEAD와 EWELD HEAD를 서로 맞출 필요는 없다.

### 처음 사용하는 사무실 PC에서

사무실의 `D:\jeet_eweld`가 없거나 비어 있을 때만 다음 clone을 실행한다. 이번 개인 PC처럼 이미 inputs가 있는 경우에는 이 문서 3.1의 설치기를 사용한다.

```powershell
git clone https://github.com/cute0prog/jeet-eweld.git D:\jeet_eweld
Set-Location 'D:\jeet_eweld'
.\tools\JEET.ps1 -Action GitSetup
.\tools\JEET.ps1 -Action Status
.\tools\JEET.ps1 -Action CreateEnv
.\tools\JEET.ps1 -Action Verify -BundleRoot 'D:\JEET_TRANSFER\EWELD_20261204'
.\tools\JEET.ps1 -Action Import -BundleRoot 'D:\JEET_TRANSFER\EWELD_20261204'
.\tools\JEET.ps1 -Action RunPrep
```

전달 폴더를 다른 드라이브에 두었다면 `BundleRoot`만 바꾼다. Import는 수신 저장소 HEAD와 인계 HEAD 및 추적 소스 해시가 일치해야 한다. 다르면 파일을 복원하지 않는다. clone의 최신 HEAD가 인계 이후 변경된 경우에는 정확한 인계 commit 확인이 먼저이며, 최신 코드 위에 옛 결과를 임의로 섞지 않는다.

Import는 일치하는 기존 파일을 재사용하고 다른 내용의 파일을 덮어쓰지 않는다. `.local`의 현재 준비 경로는 복사하지 않으므로 수신 PC의 RunPrep가 전처리 캐시를 확인하고 새 경로 표식을 기록한다. 같은 cache identity를 재사용할 수 있어도 신경망 checkpoint의 학습 재개를 검증했다는 의미는 아니다.

## 6. VEA와 같은 PC에서 운영

- EWELD는 `D:\jeet_eweld`, VEA는 `D:\jeet_vea`에서 실행한다.
- Python·환경 기준·tools·machine 설정은 각각 관리한다.
- GPU를 사용하는 작업은 두 프로젝트 합산 한 개씩 순차 실행한다.
- EWELD 도구에는 협력식 Windows mutex `Global\JEET_GPU0_SINGLE_WORKER_V1`과 관측 가능한 NVIDIA 작업 확인을 넣었다. 현재 VEA 도구가 같은 mutex를 사용한다는 검증은 없다. 두 창을 동시에 실행해도 자동으로 막힌다고 가정하지 않는다.
- EWELD 저장소 내부 쓰기 작업은 공통 작업 잠금을 사용한다. 파일 점검 프로그램의 일시적 점유는 한정된 재시도를 하며, 계속 실패하면 해당 파일과 로그를 남긴다.

VEA 전담이 같은 GPU 사용 규칙을 구현할 수 있도록 별도 전달문 `eweld/docs/operations/VEA_GPU_COORDINATION_HANDOFF_KO.txt`를 포함했다. 이번 패키지는 VEA를 직접 수정하지 않는다.

## 7. 이번 제공물의 완료 범위와 후속 실험

**완료 범위:** 독립 폴더/원격 연결, 전용 환경 생성, 원본 정리·검증, 기존 B2 원형 전처리와 분할, 원형 8모델 constructor/device 점검, 준비 audit, Git 및 PC 간 파일 인계 도구.

**실제 8모델 학습·selection 보정·test 평가를 통합 실행하는 새 EWELD runner는 이번 패키지에 구현되어 있지 않다.** `RunPrep` 종료를 주말 전체 실험 완료로 해석하지 않는다. 모델 생성 점검은 실제 forward/backward, 학습, fine-tuning, checkpoint 재개 또는 평가 검증을 대신하지 않는다. 기존 메인 작업의 B3/B4/B5를 재개하지 않는다.

후속 계획은 `configs/WEEKEND_PLAN.json`과 `docs/operations/NEXT_EIGHT_MODEL_RUNNER_TASK_KO.md`에 남겼다. 8모델 × seed42로 먼저 실제 전 과정을 확인하고, 통과 후 seed123/777로 확대한다. Global만 8 fits, 한 cluster에서 Global/Scratch/Full-FT/L2-SP는 32 fits, K3 전체는 80 fits/seed이며 3 seed는 240 fits이다(모델·cluster·seed당 L2-SP alpha 후보 하나 가정).

짧은 동작 시험의 40 steps와 최종 수렴 검증을 구분한다. 원형 Global에는 5,000→7,000→9,000→10,000 상한 선택 절차가 있고 Local 기본 상한은 모델별 2,000–4,500이다. EWELD 최종 상한은 development/monitor 근거로 결정하며 기존 KEPCO 최적값을 EWELD의 검증된 최적값으로 전용하지 않는다.

## 8. 확인 근거와 실제 PC에서 남은 확인

패키지 내부 `BUILD_VALIDATION.json`과 `validation/`에 실제 자동 시험 결과·합성 자료 전처리 점검·원형 파일 비교 근거를 포함했다. Linux 임시 작업공간의 파일/해시/로컬 Git 시험과 Windows PowerShell 정적 점검 결과다. Windows 전용 parser/파일 공유 잠금/native mutex, 실제 GitHub 로그인/Push, 개인 PC의 전체 원본·GPU 학습은 이 작업공간에서 실행하지 않았다. Windows에서 수행하는 Selftest 및 Preflight 결과를 별도로 확인해야 한다.

기준 지시서 원문은 `eweld/docs/directives`에 그대로 보존했다. 전체 원본 `jeet_final_20260903_v2.zip`은 설치 패키지의 `reference`에 있으며, 실행 코드에는 필요한 원형 9개 파일을 바이트 동일하게 보존했다. 전체 원본 ZIP은 Git 대상에 설치하지 않는다.

공식 문서(2026-12-04 확인):

- [W1] Git clone 대상 디렉터리 조건: https://git-scm.com/docs/git-clone
- [W2] Python 가상환경의 독립성과 재생성: https://docs.python.org/3.10/library/venv.html
- [W3] GitHub HTTPS 인증/Git Credential Manager: https://docs.github.com/en/get-started/git-basics/caching-your-github-credentials-in-git
