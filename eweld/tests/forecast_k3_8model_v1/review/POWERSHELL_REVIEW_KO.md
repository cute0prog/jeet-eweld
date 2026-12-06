# PowerShell 운영 코드 검토

Windows PowerShell 5.1용 설치기와 단계 실행기를 추가했습니다. 이 작성 호스트에는 `pwsh`가 없어 실제 Windows 파싱·실행을 수행하지 않았습니다. 설치기는 사용자 PC에서 package 내 PowerShell 파일 전체와 기존 COMMON.ps1을 native parser로 먼저 확인합니다.

설치기는 기존 파일을 덮어쓰지 않고 모든 목적지 충돌을 먼저 확인합니다. 새 파일은 교체 플래그 없는 MoveFileExW로 확정하며, 실패 rollback은 이번 실행이 새로 만들고 이후 hash가 바뀌지 않은 파일만 대상으로 합니다. 입력 폴더 이동, 가상환경 교체, Git 쓰기, 모델 실행은 없습니다.

실행기는 기존 EWELD 가상환경을 사용하고 실제 native 종료 코드를 보존합니다. PowerShell이 Python을 시작하지 못한 오류를 별도로 잡아 이전 종료 코드 0으로 오인하지 않게 했습니다. `ACTION_RETURNED_ZERO`는 명령의 종료 상태이며 과학적 실험 완료 여부는 Python 결과 상태가 결정합니다.

파일 잠금·백신 공유 충돌의 실제 Windows 동작은 사용자 실행에서 확인할 항목입니다. 기존 COMMON의 한정된 I/O retry와 원자 JSON 쓰기를 재사용하고, 실패 시 로그·진단 ZIP을 보존합니다. 이 설명을 Windows/GPU 실행 PASS로 해석하지 않습니다.

전송 모듈은 작은 파일 fixture 12건에서 선택 cache·checkpoint·예측 파일 보존, 원자료/가상환경/Git/타 결과 제외, SHA256·CRC 정합성, 변조·잘못된 경로·symlink·case 충돌·sidecar 불일치 거부 및 대상 파일 충돌 보존을 확인했습니다. `VerifyTransfer`는 파일을 추출하거나 덮어쓰지 않습니다.

`RestoreTransfer`는 설치된 Root만 대상으로 복원합니다. 동결한 revision pointer와 해당 revision의 설정 override, 공유 운영 소스코드까지 포함하고, 동결 당시 source/draft fingerprint가 재구성되는지 확인합니다. 같은 볼륨의 별도 임시 폴더에서 검증한 후 새 파일만 추가하고 동일 파일은 재사용합니다. 기존 충돌은 payload 변경 전에 거부합니다. 중간 실패 fixture에서는 이번 실행이 추가한 변경 없는 파일만 되돌리고 기존 파일은 보존했습니다. 이 복원 fixture는 Linux의 no-clobber hard-link 경로를 실행했으며 Windows MoveFileExW 경로의 실제 실행은 포함하지 않습니다.

`SelfTest`와 `RestoreTransfer` 실행 인수는 Python CLI와 일치하도록 추가했습니다. 결과 export·예산 진단은 별도 작은 텍스트 fixture 9건을 통과했습니다. 과학적 감사는 export가 수행하지 않으며, 기존 `EXECUTION_AUDIT.json`의 status와 SHA를 별도로 전달합니다.
