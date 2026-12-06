# 결과 수집·이동·CLI 검토

## 검토 범위

`reporting.py`와 `cli.py`를 독립 검토하고 `tests/test_reporting_cli.py`를 작성했다. 승인된 원 실험의 실행이나 실제 prediction NPZ를 요구하지 않는 작은 합성 파일 fixture를 사용했다. CLI 원 파일은 이 검토자가 수정하지 않았으며, 담당 parent가 Collect의 artifact-review 종료 코드를 반영했다.

## 반영한 보완

- 손상·누락된 `ANALYSIS_CONTRACT.json` 또는 `RUN_STATUS.json`도 수집을 막는 대신 `ARTIFACT_REVIEW_REQUIRED`로 기록하고 기존 부분 산출물을 반환할 수 있게 했다.
- 평가 manifest에 모든 필수 표와 `EVALUATION.json`, `SUPPORT_AUDIT.json`을 요구하고, 실제 committed 평가 파일 전체가 manifest에 포함되는지 확인한다. 각 표의 이름·bytes·SHA·기록된 row count, run status와 평가 포인터, 완료 unit 수와 원 점수 재구성 audit의 일치를 확인한다.
- `LATEST.json` 또는 선택된 contract가 손상되어 신뢰할 run을 선택하지 못하면 새 no-fit namespace 안의 기존 run 기록만 진단 자료로 회수한다. 선택 실패를 기록하며 COMPLETE라고 표시하지 않는다. source 검사 실패 뒤 선택된 run이 없는 경우에도 기존 no-fit 분석 기록과 실패 traceback을 보존한다.
- streaming archive 작성 중 원 파일 SHA/bytes를 검증하고, 실제 ZIP을 다시 열어 payload와 보조 파일의 전체 coverage 및 SHA를 검증한다. 같은 길이의 bit flip도 거부하고 미완료 ZIP을 제거한다. 기존 원 파일을 변경하지 않는다.
- archive payload 경로와 manifest 상대 경로의 정확한 일치를 요구한다. 일시적 파일 sharing denial은 제한 횟수만 읽기 재시도한다.
- Transfer는 검사 때 고정한 원 입력 SHA를 사용하므로 변경된 파일을 새 hash로 덮어 받아들이지 않는다. 기존 GPU 실험 재개용이 아닌 no-fit 분석 이동용이라는 범위를 유지한다.

검토 중 원 source의 vendor config JSON 4개가 PowerShell restore 허용 경로에서 빠지는 문제를 확인해 담당자에게 전달했다. 담당자가 정확한 4개 경로를 허용하도록 수정했고, parent가 그 별도 정적 검토 결과를 관리한다.

## 20개 검사 결과

`python -m unittest discover ... -p test_reporting_cli.py -v`에서 **20개 모두 PASS**했다.

검사 범위는 완료 수집의 모든 필수 표·manifest 보존, malformed status 및 pointer의 부분 증거 회수, source 실패 traceback 보존, 원 평가 파일 손상 시 진단 ZIP, 필수 audit JSON 누락·unmanifested 파일 거부, 같은 크기 파일 변조의 stream hash 거부·미완료 ZIP 제거, 경로 탈출 거부, Transfer 고정 SHA 거부, vendor JSON 보존, 제한된 sharing retry, CLI 0/2/1/130 구분, 기존 COMPLETE 상태 보존, namespace writer lock 경쟁과 해제, GPU/model import 부재이다.

Collect가 정상적으로 미완료 결과를 내보내는 경우는 export 성공 exit 0이다. `ARTIFACT_REVIEW_REQUIRED` 결과의 Collect는 exit 2로 주의를 요청한다. Run/Resume의 미완료는 2, 실패는 1, 사용자 중단은 130이며 원 실패 원인을 유지한다.

## 검증의 한계

검사는 Linux Python 환경의 합성 metadata·파일로 수행했다. 평가 fixture의 수치는 export 검증용이며 과학적 성능 결과가 아니다. 실제 Windows 파일 잠금·PowerShell 실행·사용자 PC의 전체 prediction 배열·대용량 이동 ZIP을 실행한 것으로 표시하지 않는다. exporter는 새 예측 또는 점수를 계산하지 않으며, archive 무결성 PASS와 과학적 완료 상태를 별도로 보고한다.
