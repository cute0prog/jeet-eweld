# 배포 검증 기록

기준일: 2026-12-06, Asia/Seoul

## 결론

최종 통합 시험 **68개가 모두 PASS**했습니다. 이번 기록은 업로드 도구의 동작 검증입니다. 실제 사용자 PC의 최신 결과를 수집하거나 GitHub에 업로드한 완료 보고는 아닙니다.

| 검사 | 개수 | 결과 |
|---|---:|---|
| K3/K5/no-fit 및 선택 보충 결과 수집 | 21 | PASS |
| 실제 임시 Git 저장소의 commit/push/원격 확인 | 18 | PASS |
| PowerShell 실행기 정적 검사 | 9 | PASS |
| CLI·보고서·추가 전용 설치·작업 잠금 | 18 | PASS |
| 전체 패키지 설치부터 실제 임시 원격까지 통합 | 2 | PASS |

최종 unittest 실행 시간은 13.043초입니다. 전체 출력은 같은 폴더의 TEST_CONSOLE.txt에 보존했습니다. 작성 환경은 Linux, Python 3.12.16, git version 2.56.1입니다. Python 소스 10개는 Python 3.10 문법으로도 구문 분석을 통과했습니다. PowerShell 진입점 5개는 ASCII로 작성했고, 실제 Windows에서는 실행 전 native parser 및 패키지 SHA 검사가 다시 수행됩니다.

## 확인한 결과

전체 패키지를 임시 폴더로 복사해 별도의 manifest를 만든 뒤 실제 CLI·collector·publisher를 연결했습니다. 원격 주소 검증 경계만 로컬 bare 저장소용으로 대체했으며, commit·push·원격 readback과 모든 Git blob의 바이트 확인은 실제 Git으로 실행했습니다. 합성 자료는 실제 과학적 결과가 아닙니다.

첫 업로드의 모든 원격 파일이 준비한 소스·결과와 정확히 일치했습니다. 반복 실행은 snapshot ID와 commit을 유지했습니다. 소스 변경은 새 snapshot과 새 commit을 생성하고 기존 스냅샷을 보존했습니다. 원격 hook으로 push를 거부한 뒤 재시도하면 기존 로컬 commit과 snapshot으로 업로드를 완료했습니다. GitHub에 직접 쓰는 검증은 하지 않았습니다.

K3·K5 완료 상태, 기록된 audit/evaluation 연결, 필수 큰 표, no-fit의 완료 48단위 및 14개 표를 확인하는 수집 흐름을 시험했습니다. 모든 gzip·분할 사본은 원 파일 바이트와 대조했습니다. 임시 fixture의 과학적 원 결과는 변하지 않았습니다. 현재 소스 파일의 identity도 SOURCE_FILES.json으로 결과 스냅샷에 묶었습니다.

## 이번 통합에서 반영한 수정

- 준비 결과의 보존 폴더를 PREP_METADATA로 지정해 실제 원시 cache 제외 규칙과 구분했습니다.
- 클러스터링 REPORT.html은 원 바이트를 REPORT.html.txt로 보존하고 원 경로를 manifest에 남깁니다.
- GitHub 원격 확인 뒤 로컬 보고서 저장이 실패해도 이미 확인한 업로드 사실을 유지합니다. UPLOAD_VERIFIED_REPORTING_FAILED와 비정상 종료 코드로 기록 문제를 따로 표시합니다.
- helper 사본의 자체 업로드, 압축 파일에 대한 실제 staged blob SHA, 의도하지 않은 stage, 원격 선행 이력, push 실패 후 재개를 확인했습니다.

## 실제 실행 범위와 한계

Windows PowerShell native 실행·Windows Git Credential Manager·사용자의 실제 GitHub 인증 및 네트워크는 작성 환경에서 검증하지 않았습니다. 실제 업로드 완료는 PC에서 출력되는 UPLOAD_VERIFIED 및 일치하는 원격 commit으로 판정합니다. 기존 기록을 수집·검증할 뿐 학습·추론·평가·GPU 프로세스 검사는 수행하지 않습니다.

구체적인 수집/게시 구현 검토는 COLLECTOR_REVIEW.md, GIT_PUBLISH_REVIEW_KO.md, POWERSHELL_REVIEW.md에 있습니다. 최종 시험의 수치와 범위는 BUILD_VERIFICATION.json이 기준입니다.
