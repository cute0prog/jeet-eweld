# EWELD Git 업로드 구현 검토

기준일: 2026-12-06 (Asia/Seoul). 이 문서는 실행 도구의 구현·합성 검증 기록이며, 실제 사용자의 GitHub 업로드 완료 기록이 아니다.

## 실행 범위

`publisher.py`는 기존 `D:\jeet_eweld` Git 저장소의 현재 이름 있는 branch를 사용한다. `origin`의 fetch/push URL은 `cute0prog/jeet-eweld`의 HTTPS 또는 SSH 주소여야 한다. 다른 목적지, credential이 들어간 URL, 여러 push URL, mirror remote, 진행 중인 merge/rebase는 자동 처리하지 않는다. 사용자의 기존 `user.name`과 `user.email`을 유지한다.

소스는 명시된 root README·Git 설정 파일, `tools`, EWELD code/configs/scripts/tests/environment/docs 및 `eweld/SOURCE_PROVENANCE.json`을 선정한다. 중요 결과는 `eweld/docs/experiment_records` 전용 범위로 구분한다. 원 inputs/cache/results, 환경, checkpoint, 원 예측 배열과 ZIP을 Git에 강제로 추가하지 않는다. 새 결과 기록의 gzip 텍스트는 허용하며, 전용 archive 범위의 정확한 파일만 기존 `*.gz` ignore와 무관하게 추가할 수 있다.

새 파일은 **45 MiB 이하**로 제한한다. 이는 이번 패키지의 운영 기준이다. 이미 로컬의 미업로드 history에 존재하는 파일은 별도로 확인하며, 100 MiB를 넘는 blob 또는 제외 경로가 있으면 업로드를 중단한다. 현재 HEAD에서 삭제했더라도 이전 미업로드 commit에 남은 원 데이터는 거부한다. 자동 history 수정은 하지 않는다.

## 업로드 전에 확인하는 것

1. 현재 branch·HEAD·논리적 index가 준비 시점과 같은지 확인한다.
2. source/result의 실제 bytes·SHA256을 다시 읽고 계획과 대조한다.
3. 무관한 파일이나 원 데이터가 이미 stage돼 있으면 index를 보존하고 중단한다.
4. 원격 branch를 조회하고 fetch하여, 원격 commit이 현재 로컬 HEAD에 포함되는지 확인한다. remote-ahead/diverged이면 staging 전에 중단한다.
5. 정확한 파일명 목록을 NUL pathspec으로 stage한다. 폴더 전체를 `git add`하지 않는다.
6. stage된 Git blob의 bytes와 SHA256이 준비한 실제 파일과 같은지 확인한다. CRLF/clean filter가 원본 bytes를 바꾸면 commit 전에 중단한다.
7. commit hook 이후에도 계획 밖 파일이나 달라진 tree가 없는지 확인한다.
8. 미업로드 commit의 경로·blob 크기·명확한 private key/GitHub token 패턴을 확인한다. 의심 문자열 자체는 출력하지 않는다.

원격 반영에는 일반 `git push origin HEAD:refs/heads/<현재 branch>`만 사용한다. `reset`, `clean`, 강제 push, 자동 pull/rebase, remote 변경, 모델 실행은 포함하지 않는다. stage 직전 index의 bytes는 로컬 evidence에만 보관한다.

## 완료 상태

- `UPLOAD_VERIFIED`: push 뒤 `ls-remote`에서 확인한 원격 tip이 업로드한 로컬 commit과 같다.
- `LOCAL_COMMIT_SAVED_PUSH_FAILED`: Git Push가 실패했으며 로컬 commit과 준비 결과는 보존돼 있다.
- `VERIFICATION_PENDING`: Push는 성공했지만 원격 readback에 실패하거나 그 사이 branch tip이 달라졌다. 업로드 검증 완료로 표시하지 않는다.

동일한 소스·결과로 다시 실행하면 빈 추가 commit을 만들지 않는다. 이미 성공한 commit을 그대로 확인하거나, 보존된 로컬 commit을 일반 push로 다시 전달한다.

## 기술 검증

별도 임시 Git 저장소와 로컬 bare origin을 이용한 **17개 unittest가 모두 PASS**했다.

- 최초 commit/push와 원격 commit 조회 일치
- 내용이 같은 두 번째 실행에서 추가 commit 없음
- 수정·추가·삭제된 소스 반영
- 무관한 사전 stage 및 raw data stage 거부, index 보존
- 계획 이후 source 또는 index 변경 거부
- Git line-ending 변환에 따른 byte 불일치 거부
- 원격 선행 commit이 있으면 staging 전 중단
- HEAD에서 삭제했지만 outgoing history에 남은 raw data 거부
- Push 실패 시 로컬 commit 보존
- Push 성공 후 readback 실패를 `VERIFICATION_PENDING`으로 구분
- ignore된 archive `.csv.gz`/`.json.gz`/분할 gzip의 명시적 포함
- 명확한 token 및 크기 제한 위반 거부
- 실제 전체 도구 패키지를 `tools/github_archive_v1` 아래에 복사했을 때 self-blocking token·파일 형식 없음
- 목적지 URL과 소스/결과 경로 구분

검증은 Linux의 설치된 Git에서 수행했다. **사용자 PC의 Windows Git/Git Credential Manager·실제 GitHub 네트워크 push·실제 결과 전체의 업로드는 수행하지 않았다.** 그 실행 상태는 사용자 PC에서 생성되는 `PUBLISH_RECEIPT.json` 및 `UPLOAD_VERIFIED` 출력으로 확인한다.
