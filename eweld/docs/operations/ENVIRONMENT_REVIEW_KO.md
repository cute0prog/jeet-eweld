# EWELD 전용 환경 기준 V2

2026-12-04 KST. 첨부 V2 분리안에 따라 이전 공유 Python 탐색 지침을 대체한다.

- 실제 실행 Python은 `ROOT/eweld/.venv_paper310/Scripts/python.exe`로 고정한다.
- Python 3.10.x, 64bit를 요구하고 원 성공 기록의 3.10.10과 실제 patch 일치 여부를 별도로 기록한다.
- `personal_pc_declared_freeze.txt`의 87개 정확 핀을 `requirements.lock.txt`(86개)와 `requirements.torch.txt`(torch 2.5.1+cu121)로 나누었다.
- freeze는 제공된 선언 자료이며 새 EWELD 환경 설치/실행의 증거가 아니다. 원형과의 비교는 `environment_comparison.json`이다.
- 새 환경 생성 뒤 전체 87개 metadata, pip check, import, 실제 CUDA 소형 연산, 실제 Python 경로를 기록한다.
- 기본 Python은 새 환경을 만드는 데만 사용한다. VEA 환경/전역 환경에 패키지를 설치하지 않는다.
- 기존 미완료 환경은 보존한다. 도구 소유 생성 journal/경로/lock 해시를 확인한 경우에만 사용자가 선택한 `-ResumeEnvironment`로 설치를 이어갈 수 있다.
- 머신별 확인은 `.local/environment`, `.local/machine.json`, `eweld/results/reports`에 기록한다. Git에 넣는 것은 선언 환경 기준이며 다른 PC의 machine 설정이나 가상환경이 아니다.
- 제공 VEA 문서의 GTX1080/CUDA 정보는 이전 로그의 근거다. 현재 EWELD GPU는 Preflight 결과로 확인한다.

실행 방법과 인계 절차는 `WORKSPACE_SETUP_V2_KO.md`를 따른다. 이 환경 점검은 실제 신경망 학습을 수행하지 않는다.
