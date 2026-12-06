# EWELD 중요 결과 수집 모듈 검토

## 구현 범위

`payload/jeet_git_archive/collector.py`의 공개 API는 `collect(root, work_dir, source_files=None)`이다. Git stage·commit·push는 별도 게시 모듈이 수행한다. 이 모듈은 기존 완료 상태와 파일 해시를 확인하고, 원 실험 파일을 읽어 저장용 스냅샷을 생성한다. 학습·예측·재평가·GPU 프로세스 관찰은 수행하지 않는다.

필수 수집 대상은 완료된 K3 `main_v1_826ed2c65a037a1f92bd7021`과 K5 `main_v1_0afc08a3ce69144de1669435`이다. 실행 contract·최종 상태·기록된 execution audit PASS·evaluation fingerprint를 연결해 확인한다. `METRICS.json`이 선언한 전체 결과 파일의 SHA256과 크기를 확인하므로 compact ZIP에서 제외됐던 `CUSTOMER_MONTH_SEED.csv`도 원 PC에서는 반드시 존재해야 한다.

`nofit_size_factor_v1` 네임스페이스가 있으면 `LATEST`가 가리키는 완료된 48개 분석 단위, 최신 평가 manifest, 14개 결과 표, support audit, 원 점수 재현 audit을 수집한다. 분석 중이면 같은 writer lock으로 구분한다. 이 잠금은 GPU 공유 정책과 관계없다. 네임스페이스 자체가 없으면 `NOFIT_NOT_PRESENT`를 명시한다.

sMAPE 진단, 3개 기법 클러스터링 비교, 준비 결과는 기존 완료/READY 상태를 확인해 선택 수집한다. 진단은 audit outputs, 클러스터링은 evidence manifest, 준비 결과는 preparation/partition artifact SHA를 사용한다. 원시 데이터·hourly/window 배열·W168 원 업체별 값·예측 NPZ·checkpoint·가상환경·인증/콘솔 로그·반환 ZIP 컨테이너는 포함하지 않는다. 클러스터 평균 프로파일은 기존 비교 표로 보존한다.

## 보존 형식

경로는 `eweld/docs/experiment_records/snapshot_<content_id 앞20자>/`이다. 소스/결과의 정상 파일을 가리키는 상대 경로는 JSON 메타데이터에 기록하고, 실제 보존 폴더에는 재귀 `.gitignore`에 걸리는 `results`·`runs` 디렉터리를 만들지 않는다. 준비 메타데이터는 게시 모듈의 원 cache 제외 규칙과 충돌하지 않도록 `PREP_METADATA/`에 보존한다. 원 클러스터링 HTML 보고서는 원 바이트를 그대로 `REPORT.html.txt`로 보존하고 매핑에는 원 파일명을 기록한다.

`SOURCE_FILES.json`은 같은 커밋에 저장할 현재 소스의 `{path,bytes,sha256}`를 기록한다. 결과·소스의 파일 해시와 수집 정책으로 snapshot ID를 계산한다. Git HEAD, 현재 시각, 이전 archive는 snapshot ID에 넣지 않는다. 따라서 동일한 파일 집합으로 다시 실행하면 검증된 기존 스냅샷을 재사용하고 LATEST도 바이트 단위로 유지한다.

5 MiB 이상 CSV/JSON 등은 `mtime=0`, 빈 gzip filename으로 손실 없이 압축한다. 압축 후에도 파일 하나가 45 MiB를 넘으면 원 바이트를 32 MiB 조각으로 나눠 gzip으로 보존한다. 각 조각 및 전체 원 파일 SHA, 원 크기, 복원 방법을 기록한다. 저장 후 독립적으로 해제하여 원 파일 SHA와 대조한다. 크기 때문에 필수 CSV 행을 버리거나 파일을 제외하지 않는다. `.gitattributes`의 `* -text`는 Git 개행 변환으로 보존 SHA가 달라지는 것을 방지한다.

## 검증

Python 표준 라이브러리 unittest 21개가 통과했다. 핵심 검증은 완료/미완료 구분, 기록과 실제 CSV 해시 불일치 차단, 평가 fingerprint binding, nofit 48단위/현재 manifest, writer lock, gzip·분할 복원, 동일 입력의 재실행, 소스 변경 감지, 기존 immutable 스냅샷 변조 보존, 경로 탈출·symlink 차단, 선택 진단/클러스터/준비 manifest 대응이다. K3·K5·nofit·sMAPE·클러스터·준비 결과를 모두 포함한 통합 fixture에서 생성된 stage 경로 전부를 실제 publisher.path_policy로 확인했다. Synthetic fixture는 실제 과학적 결과 재평가를 대체하지 않는다.

첨부된 최신 K5 완료 ZIP의 실제 `EXECUTION_CONTRACT.json`, `RUN_STATUS.json`, `EXECUTION_AUDIT.json`, `METRICS.json` 필드와 평가 fingerprint 계산을 별도로 확인했다. 실제 K3 evaluator/coordinator, nofit coordinator, 클러스터 비교 및 준비 모듈의 파일명·manifest 구조와 대조했다.

이 검토 환경에는 사용자 PC의 최신 전체 결과 디렉터리와 Windows 실행 환경이 없다. 실제 원 PC에서 완료 판정/해시 확인을 다시 수행해야 한다. 여기서 GitHub 업로드나 사용자 PC의 전 결과 수집이 완료됐다고 표시하지 않는다.
