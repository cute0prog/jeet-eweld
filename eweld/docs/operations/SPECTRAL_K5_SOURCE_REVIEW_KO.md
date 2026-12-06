# Spectral K5 실행기 — 변경 근거와 검증 대응

## 범위와 출처

본 실행기는 Master가 수용한 K3 8모델 실행기 실제 source snapshot을 바탕으로 새 namespace에 구성했다. 121개 captured source/evidence는 코드뿐 아니라 설정·실행계약·Global metadata를 포함한다. 원 forecast 모듈의 생성 identity는21개 source file로 구성되어 있으며 Global import에서 이 실제 목록과 바이트를 확인한다.

직접 입력 ZIP SHA256:

`6d96bcc53f6974bb8a4b6c34c5bb636b9910e17e72059f213417508e660a532b`

그 안의 NOFIT 검토·K5 설계 ZIP SHA256:

`c0413f26008f7a92f98c558278e799ce3a2a912e3f3660218722027025bb44c5`

accepted K3 fingerprint:

`826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94`

저장 K5 membership CSV SHA256:

`01cfe49bd9446b5ae866d20420025c0dc10b6615a6f78c5938a09587a0e05e2d`

저장 K5 assignment digest:

`a311be31d3194ebc826236a63903d74bcb76b5d19fc35c770d1fdd857937b84d`

최신 K5 지시서, Master decision, 원 검토표·그림과 내부 설계 ZIP은 `authority/master/`에 원본 그대로 보존했다. 실제 설치되는 source/config별 SHA와 크기는 `PACKAGE_PAYLOAD_MANIFEST.json`에서 확인한다.

## 코드 변경 대응

| 영역 | 적용 내용 | 원 자료/보존 사항 |
|---|---|---|
| `data.py` | 원 K3 preparation reader에 고정 K5 membership overlay, TRAIN 참여/창 수 검사 | raw ETL·K3 partition 파일 재작성 없음 |
| `protocol.py` | 5군집,384 state, 기존 모델별 객체 일치 검증 | cap/alpha/lr/batch/sampling 계약 유지 |
| `runtime.py` | 바이트 변경 없음 | 기존 native training·best-state·checkpoint·전이 검증 유지 |
| `shape_k5.py` | 156+41/41/36/18/20의 8모델48형상 | runtime의 K3 전용 shape 함수를 편집하지 않음 |
| `global_reuse.py` | 원 generation→K5 consumer 의존성 검증과 add-only import transaction | 원 job fp/spec/native identity/best state/원 summary 유지 |
| `worker.py` | 별도 shape 및 native Global 검증 dispatch | production Global fit 명시적 거절 |
| `coordinator.py` | 분리된 namespace/동결/384 register/80 calibration/48·10 gate/재개 | K3 current pointer 변경 없음 |
| `evaluation.py` | c0–c4 및 고정64/192/320 출력, 실제 TRAIN n | 기존 scoring·seed→customer 집계 유지 |
| `statistics.py` | 바이트 변경 없음 | sMAPE·0/signed·0div0 및 기존 수치 정책 유지 |
| `comparison_k3.py` | 실제 K3 NPZ origin/target 대조,153업체 paired 기술통계 | 실패·비유한 결과를 원 분모에 남김 |
| `diagnostic_k5.py` | 새 K5 예측에서만 zero/low-positive/other-positive/signed 기여 | TRAIN positive P10,0/정의 변경 없음 |
| `audit.py` | state/calibration/표/support/Globalproof/nofit기여 audit | export CRC/SHA와 scientific audit 분리 |
| `reporting.py` | 부분/완료64행 ZIP, 과거Global·신규local·단계시간 분리 | 예측 배열/가중치 재평가 없음 |
| `transfer.py` | K5 binary전체+원Global생성 및 paired support reference 이관 | K3local/raw/venv/Git 제외; add-only restore |
| `cli.py`·PowerShell | 실제 action/exit 전파, same-workspace lock, partial export | GPU PID 확인·VEA차단·프로젝트 간 GPU mutex 사용 없음 |

## Global 검증은 무엇을 확인하는가

메타데이터만 존재한다고 `IMPORTED_VERIFIED`를 부여하지 않는다. 원 K3 contract SHA와 수용 fingerprint, 24개의 candidate 좌표 및 원 best SHA, 기존 source21개, 공유 operational source, runtime/vendor, 원 job spec fingerprint의 재구성, 모델별 fit/scaler/batch 설정 및 runtime 버전을 확인한다.

소비될 ordered156의 실제 TRAIN/MONITOR 값·mask·창·키·sampling identity를 재계산한다. 바뀌는 K5 membership metadata만 명시적으로 구분하고, actual Global 입력을 바꾸는 차이는 허용하지 않는다. 원 가중치를 재해시한 뒤 CPU에서 원 native constructor를 구성하여 selected best tensor의 key/shape/dtype/finite 및 strict restore를 확인한다. 검증 단계에서 fit/predict는 호출하지 않는다.

확인된 원 생성 자료를 새 Global job에 복사하고 원 summary를 별도로 보존한 뒤, source generation과 K5 consumer를 묶는 proof/audit를 기록한다. 완료 summary는 마지막에 기록한다. 중간 복사 실패 시 완료로 표시되지 않으며 다음 호출은 동일 바이트를 확인해 가져오기를 마칠 수 있다.

현재 revision의 완료 import도 이후 실제 bytes/proof/source/data가 달라지면 거절한다. 검증 실패는 자동 Global 학습이나 다른 model/seed 가중치 선택으로 이어지지 않는다. K3 local weights/coefficients를 K5 local에 가져오는 경로도 사용하지 않는다.

DEV/TEST 예측 bank는 imported fit과 별개다. K5에서는 원 fit을 복원해 새 DEV/TEST bank를 계산하고 각각의 best SHA·job fingerprint·원 keys/target를 확인한다. K3 TEST reference bank는 새 frozen 계약과 DEV gate가 성립한 후 실제 support 대조용으로만 연다.

## 재개와 full transfer

완료 job은 best SHA와 specification을 확인하고 재학습하지 않는다. 미완료 job의 native full checkpoint는 원 runtime의 검증 정책을 그대로 따른다. 가중치만 복원한 새 optimizer 학습을 checkpoint resume으로 보고하지 않는다. 이관 시 generation identity와 consumer proof를 보존하고 절대경로만 필요 범위에서 재위치시킨다.

원 Global past time은 새로운 local fit time에 합산하지 않는다. 비용의 직접 fit ledger, worker envelope, stage/command wall time은 범위가 겹칠 수 있다. export는 기존 text evidence를 읽어 비용표를 갱신하며, 현재 export 자신의 완료시간은 archive를 다시 열어 자기해시를 바꾸는 대신 receipt에 기록한다.

## 검증표

최종 실행 수는 `qa/BUILD_VALIDATION.json`에 기록한다. 합성 fixture는 아래 실제 위험을 겨냥한다.

| 위험 | 검증 동작 |
|---|---|
| 배정 변조/순서 변경 | accepted CSV byte/hash/digest/ordered156 대조 및 변조 거절 |
| 잘못된 TEST gate | missing c4, duplicated calibration 좌표, single seed, model별 실패를 거절 |
| Global metadata만 복사 | actual bank/sampling/binary/native source/proof 검증과 변조 거절 |
| import 중단 | 완료 summary 없음 확인, 동일 byte를 보존한 재호출 완료 |
| generation identity 덮어쓰기 | 실제 accepted DLinear 원 fingerprint 재구성 대조, 별도 consumer proof 확인 |
| 실제 target 불일치 |153 NPZ 기반 exact 비교; 잘못된 target를 rehash한 경우도 거절 |
| 불완전 결과가 평균에서 사라짐 | 누락/비유한/실패 고객의 원 행과 분모 유지, primary null 처리 |
| sMAPE 정의 변화 | zero/signed/0div0, bin contribution reconciliation, customer-seed 집계 |
| n18가TEST17로 바뀜 |80calibration fixture에서 actual TRAIN n18 확인 |
| 과거Global비용 재계산 | historical100초와 newlocal7초의 별도 분류 fixture |
| 기존K3오염 | 설치 이전 해시·충돌 전수 확인, 기존raw/cache/source/pointer 보존 |
| Windows 파일점검 sharing | 제한횟수 retry/해제 및 비sharing오류 즉시 반환 fixture |
| PC이관 실패 |369-file synthetic bundle 왕복/재Restore0추가/기존파일충돌보존 |
| 설치/CLI 잘못된 매핑 | 실제 PS action map/exit 코드 정적 계약; 사용자PC native parser 별도 |

제작 환경의 테스트는 합성 자료와 mock native probe를 사용한다. production GPU 모델·실제 raw/NPZ/best weight가 이 환경에 있는 것으로 간주하지 않는다. 실제 Windows/고정환경/Global24/48shape/32smoke/360local의 검증은 사용자 PC에서 구분하여 기록한다. 제작 과정의 PASS가 scientific production PASS를 대신하지 않는다.

## 결과 해석

K3를 유지한 post-hoc K5 민감도이다. 18군집은 warning이고 불리한 결과도 포함한다. 원2021 holdout을 이미 보았으므로 새 confirmatory holdout을 주장하지 않는다. membership/size factor/일부모델채널/local모델수/비용이 함께 바뀐다. 세 clustering기법 모두 또는 순수K인과효과로 일반화하지 않는다. 새로운 CI/p값은 생성하지 않는다. 기존 NOFIT의 수용된 결론을 다시 확인하도록 요구하지 않으며 standalone B5는 시작하지 않는다.
