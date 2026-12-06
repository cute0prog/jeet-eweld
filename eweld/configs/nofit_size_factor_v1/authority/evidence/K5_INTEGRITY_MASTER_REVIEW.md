# EWELD K5 Master 무결성·완료·지원 검토

기준일: 2026-12-06, Asia/Seoul

## 판정

**PASS — 2,178개 파일·기록·관계 검사를 통과했다.** 수신 handoff의 무결성과 포함 실행·보정·평가 기록의 일관성을 확인했다. 현재 결과를 완료하기 위한 추가 학습이나 Resume가 필요하다는 근거는 없다.

## 직접 검토한 내용

- 수신 ZIP: 7,185,653 bytes, SHA256 `35faf682eaefa73fb0128e5a153d0258edf69256c058c2d91ada0ff47fe50f2d`. 첨부 sidecar와 일치.
- ZIP 65개 항목의 CRC, handoff manifest의64 payload 해시·크기와 정확한 목록을 확인했다.
- 별도 첨부 MD는 ZIP 보고서와 동일한 bytes다.
- source_evidence 36파일을 포함된 원 export manifest의 정확한 member/해시·크기와 대조했다.
- 후속으로 복원된108,356,423-byte 원 final ZIP의전체파일 SHA를확인했고, 원 EXPORT_MANIFEST와복사36파일의실제member bytes도직접대조했다. 선택한37 member를읽을때의CRC까지검사된다.
- JOB_REGISTER의 정확한384 상태행을 model/seed/method/cluster 행렬로 확인했다. **신규local360 COMPLETE + 과거Global24 IMPORTED_VERIFIED**이며 구조적fallback은0이다.
- 모든 상태의 train n, audit/calibration에 연결된 fingerprint·best-state 식별자, selection/test bank 기록을 대조했다.
- DEV80셀은3seed COMPLETE이며 실제TRAIN n41/41/36/18/20을 사용한다. 선택에 TEST 성능을 사용하지 않았다는 기록과 coefficient fingerprint 연결이 일치한다.
- TEST384개 bank binding은 각 job fingerprint/best-state 기록과 연결된다. 전체64/seed192/cluster320행의 COMPLETE 기록을 확인했다.
- K3/K5 지원감사 파일의153고객별 target/key digest, 전체 key digest, target 수 및 군집 배정이 최종 evaluation SUPPORT와 일치한다. target은seed당1,232,640개다.
- TEST 군집 크기는40/41/35/17/20이다. U123·U134·U245의원품질0-window 제외와모델실패별추가제외없음 기록을 구분했다.

## 직접 반복하지 않은 범위

현재 첨부는약7.19MB handoff다. 이후 원 final ZIP도복원하여 전체압축파일 SHA와원manifest·선택36소스파일의실제bytes를직접확인했다. 다만 **원 compact ZIP의21,015 payload 모두에대한 개별 SHA/CRC 검사**를다시반복한것은아니다. 이전 PARTIAL→최종 COMPLETE 사이의380기존상태·예측 bank 보존 비교는이전PARTIAL이없는현재검토에서포함보고서에근거한다.

실제 NPZ의 origins/targets를 PC에서 대조했다는 감사 기록은 확인했지만, Master가 없는 NPZ나 full checkpoint를 다시 연 것은 아니다. current_source_equals_frozen PASS 또한 실행 감사의 기록이며, 현재 handoff에서 전체 소스를 직접 재해시한 것으로 확대하지 않는다. 추가학습·예측·CI·p-value는수행하지않았다.

## 월별 자료의 누락과 가장 가벼운 후속 작업

| 파일 | 기록 행 수 | 크기(bytes) | 이번 handoff | 원 compact manifest |
|---|---:|---:|---|---|
| MONTH_SUMMARY.csv | 768 | 336,728 | 없음 | 있음 |
| CUSTOMER_MONTH.csv | 108,864 | 40,540,506 | 없음 | 있음 |
| CUSTOMER_MONTH_SEED.csv | 326,592 | 104,582,336 | 없음 | 없음 |

**월별 요약과고객별3seed평균자료는이미생성되어 원compact에있으며, Root가그원ZIP을복원해이번턴에서직접분석하기로했다.** 104,582,336-byte CUSTOMER_MONTH_SEED만 원compact의텍스트크기제한으로생략되었다. handoff에앞의두파일이없다는이유로사용자에게다시수집하거나새실험을요청할필요는없다.

이는연간K5결과수용을막는오류가아니다. 연간Hierarchical severe0을월별무위험으로확장하지않도록기존파일을활용한 R4.7용무학습분석이적절하다.

1. 복원한기존 MONTH_SUMMARY.csv를사용한다.
2. 복원한기존 CUSTOMER_MONTH.csv에서 월별negative/severe 대상수·대상ID·worst gain과 K3/K5 변화표를분석한다. TRAIN·TEST 지원정의와3seed고객평균집계는변경하지않는다.
3. seed별월위험까지필요하면PC에있는 CUSTOMER_MONTH_SEED를읽어작은요약/예외표를만들거나 gzip/sidecar로전달한다.
4. 월별자료를만들기위해추가학습·예측·환경변경을요구하지않는다. 원예측캐시도재생성할필요가없다.

월별지원고객수는1–12월153/153/152/151/149/145/141/137/135/133/126/126이다. 월별NTR을153고정분모로계산하면안된다. 원고에는이번연간/seed/cluster검토와root의월별무학습수치분석결과를각각실제완료범위로연결한다.

## 근거

`HANDOFF_MANIFEST.json`, `provenance/ORIGINAL_EXPORT_MANIFEST.json`, `review/SOURCE_COPY_VERIFICATION.json`, `source_evidence/JOB_REGISTER.json`, `EXECUTION_AUDIT.json`, `K3_K5_TEST_SUPPORT_AUDIT.json`, `calibration/CALIBRATION.json`, `evaluation/SUPPORT.json`, `evaluation/METRICS.json`, `provenance/INPUT_RESULT.receipt.json`.
