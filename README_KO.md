# JEET EWELD — 독립 작업공간 V2

저장소: https://github.com/cute0prog/jeet-eweld.git  
기본 로컬 root: `D:\jeet_eweld`  
현재 도구 범위: **PREPARATION_ONLY**. 실제 8모델 학습·보정·평가 실행기는 후속 구현 대상이다.

사용법은 [WORKSPACE_SETUP_V2_KO.md](eweld/docs/operations/WORKSPACE_SETUP_V2_KO.md)를 따른다.

| 위치 | 역할 |
|---|---|
| tools | 관리 명령 `JEET.ps1` |
| eweld/code, scripts | 구현과 단계별 실행 |
| eweld/configs, environment | 계획·환경 버전 기준 |
| eweld/docs, tests | 운영 문서·원 지시서·소형 시험 |
| eweld/inputs, cache, results | 원본·파생 자료·결과, Git 제외 |
| eweld/.venv_paper310, .local | 이 PC의 환경·설정·로그, Git 제외 |

```powershell
Set-Location 'D:\jeet_eweld'
.\tools\JEET.ps1 -Action Status
.\tools\JEET.ps1 -Action CreateEnv
.\tools\JEET.ps1 -Action RunPrep
```

새 PC에서 clone한 직후에는 먼저 `-Action GitSetup`을 한 번 실행한다. 현재 inputs만 복사한 최초 개인 PC는 배포 ZIP의 `00_INSTALL.ps1`을 먼저 실행한다.

GitHub에는 소스·설정·환경 기준·문서를 저장한다. 원본과 결과는 `Export`/`Verify`/`Import`로 인계하고, 가상환경은 PC마다 재생성한다. VEA와 EWELD의 GPU 작업은 합산 한 개씩 순차 실행한다.
