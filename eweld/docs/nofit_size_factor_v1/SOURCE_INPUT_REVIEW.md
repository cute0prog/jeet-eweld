# EWELD K3/K5 무학습 입력·계수 판독 검토

작성 범위: `jeet_size_nofit_v1/inputs.py`, `tests/test_inputs.py`.
이 문서는 도구의 입력·계수 처리 기술 검토이며 새 TEST 성능 평가 결과가 아니다.

## 1. 사용한 원본과 신뢰 연결

직접 첨부된 Master handoff의 `02_PROMPT_EWELD_NOFIT_SIZE_FACTOR_V1.txt` 전문 및 실제 K3/K5 `statistics.py`, `predictions.py`, `protocol.py`, `data.py`, `evaluation.py`, `coordinator.py`, `audit.py`를 확인했다. 실험 실행 모듈은 import하지 않는다. 기존 모델이나 checkpoint를 로드하지 않는다.

다음 연결로 원본 판독을 제한한다.

1. Master `FILE_MANIFEST.json`의 SHA256을 도구 안에 고정한다: `3d0eebbb250acc5088a074047c72aa8bc616e53797c6d650eb7c5c4a9fcba8cb`.
2. 첨부 원 contract, source manifest, 완료 상태, TEST support, coefficient CSV, 공식 요약표, 월별 원 요약표를 이 manifest로 검증한다. PC의 해당 원본은 첨부 값과 SHA/bytes가 같아야 한다.
3. 원 source manifest는 `files` 목록만의 hash가 아니다. 실제 Coordinator에 따라 `fingerprint` 필드를 제외한 전체 source 객체의 canonical JSON hash를 검증한다. 원 Python·vendor·원 config·공유 운영 소스 파일은 byte identity만 확인하고 실행하지 않는다.
4. 승인된 원 `EXECUTION_AUDIT.json`의 SHA256은 K3 `56f7b05b26d4df551a74b8a40112cafa0426afb38109c4615e92e7230d0c3b9d`, K5 `9eaf85a6a3d0ea72f0237790fc3f9038707bc96d9010078204c5262eef0d921c`이다. 두 audit의 평가·보정 fingerprint를 원 함수 정의대로 재계산한다.
5. 평가 fingerprint에 포함된 `SUPPORT.json` identity를 검증하고, 그 안의 prediction-bank binding이 고정한 각 `PREDICTION_BANK.json` hash를 확인한다.
6. 실제 소비하는 고객 NPZ의 bytes/SHA를 검증한다. NPZ 내부의 고객·TEST role·kWh·job fingerprint·dtype·horizon·origin·target 및 manifest의 두 key digest를 확인한다.
7. Master의 `K3_K5_TEST_SUPPORT_AUDIT.json`에 기록된 **153개 고객별 canonical origin/target digest**와 정확히 대조한다. 고객 수나 배열 크기가 같은 대체 입력도 거부한다.

이 과정은 이미 승인된 checkpoint를 다시 실행하는 독립 모델 재현 검증을 뜻하지 않는다. 승인된 실행 증거와 이번 무학습 계산에서 실제 소비하는 배열의 연결을 검증하는 것이다.

## 2. 실행 경로와 지원

K3와 K5는 지시서의 production run 상대 경로와 전체 fingerprint를 사용한다. technical smoke는 허용하지 않는다. 현재 저장소 Root에서 상대 경로로 원본을 찾으며, contract·summary 안의 과거 `D:` 절대 경로를 따라 모델이나 anchor 파일을 열지 않는다.

고정 모델은 DLinear, NLinear, TiDE, TSMixer, iTransformer, PatchTST, NBEATS, NHITS이고 seed는 42/123/777이다. TRAIN 156명과 K3 66/48/42, K5 41/41/36/18/20 membership을 보존한다. TEST는 정확히 153명, 총 51,360개 origin이며 U123/U134/U245는 원 품질 지원상 TEST window가 없는 고객으로 보존한다.

월별 분모는 153/153/152/151/149/145/141/137/135/133/126/126을 확인한다. 분모만 확인하는 데 그치지 않고 두 partition의 원 월별 고객 목록이 같은지, 각 NPZ의 실제 origin month와 그 고객 목록이 일치하는지도 확인한다.

`JOB_REGISTER.json`의 실제 형식은 `rows` list이다. 전체 K3 240개, K5 384개 상태를 승인 audit의 job evidence와 연결한다. 새 계산에서 필요한 bank는 Global·FullFT raw·L2-SP raw뿐이며, Scratch 원 배열과 DEV 원 배열은 읽지 않는다. K5 Global은 같은 모델·seed의 K3 Global generation fingerprint와 best-state SHA에 연결되어야 한다. K3/K5 Global bank는 같은 시간·target key를 가져야 한다. 압축 컨테이너 bytes 자체를 partition 간 동일성의 추가 조건으로 삼지는 않는다. 각 컨테이너의 자기 승인 manifest SHA와 실제 payload SHA는 별도로 검증한다.

## 3. 128개 계수 재구성

K3/K5의 원 `statistics.py`는 byte-identical이며 SHA256은 `e55a5600ea20e02c31d03678911ce5aaea6b28753279a5c777324a0b8a573f37`이다. parent package에 이 파일을 그대로 `source_statistics.py`로 넣고 identity를 검증한다. 이 파일은 numpy/pandas 기반 통계 함수이며 Torch, GPU, forward 실행을 import하지 않는다.

원 `hierarchical_components`에 기존 fixed lambda, 원 DEV 3-seed gain 슬롯, actual local TRAIN n을 전달해 공식 H를 재구성한다. 원 finite-gain 처리, ddof, 0.10 stability floor, 0.05 grid, Python nearest ties-to-even, clamp와 0 사유를 모두 대조한다. fixed lambda를 재선택하는 함수는 호출하지 않는다.

새 식은 같은 연산 순서로 `lambda_fixed * f_seed * 1.0 * stability_factor`를 계산한 뒤 원 grid 반올림을 적용한다. 원 size factor를 나눠 복원하는 계산은 하지 않는다. 이는 원 size factor가 0인 유효 gain 부재 경우에도 안전하다. 0 gain, fixed=0, finite gain 부재를 양수로 바꾸지 않는다.

실제 첨부의 K3 48셀/K5 80셀 모두 공식 H 재구성 및 Master 예상 size1 계수 대조를 통과했다. 변경 셀 수는 K3 44, K5 78이고 새 계수 범위는 K3 0–0.85, K5 0–0.90이다. 이는 계수 검증이며 성능을 뜻하지 않는다.

출력 계수 행에서 `analysis_variant=size_factor_one`, `effective_size_factor=1.0`, `size1_effective_size_factor=1.0`이다. 원 크기 항은 `official_effective_size_factor` 및 `source_hierarchical_components`에 보존한다. 원 `lambda_hierarchical`와 새 `lambda_size1`를 분리한다.

## 4. 실제 NPZ 형식과 정밀도

원 writer의 필드는 `origins_ns`, `y`, `prediction`, `customer_id`, `role`, `unit`, `job_fingerprint`이다. `origins_ns`는 int64, y와 prediction은 float64이다. `np.load(..., allow_pickle=False)`로만 읽으며 이 dtype이 달라진 payload를 조용히 upcast하여 수용하지 않는다. 원 부호·0 target·음수 prediction을 그대로 반환한다. 값 제거, clipping, epsilon, target 교체, support 교집합 축소를 수행하지 않는다.

`iter_blocks`는 partition/model/seed 단위 안에서 고객 한 명의 Global·FullFT raw·L2-SP raw만 동시에 읽는다. 반환 배열은 모델별 통계 모듈로 넘기며, 전체 prediction bank를 합쳐 메모리에 유지하지 않는다. 소비 파일 evidence에는 relative path, 실제 bytes/SHA, dtype, origin/target 수, canonical target digest와 job fingerprint를 기록한다.

누락 캐시는 실제 경로와 함께 명시적으로 실패한다. summary MAE로 raw 예측을 대체하거나 모델을 새로 실행하지 않는다. 일시적인 Windows sharing denial은 제한 횟수만 재시도하고 원본 파일을 이동·삭제·교체하지 않는다.

## 5. 이동용 입력 목록

`transfer_files(context)`는 이번 검사에서 읽은 원 metadata/source와 필요한 Global·FullFT raw·L2-SP raw TEST NPZ의 예상 identity 목록을 반환한다. 실제 pack 단계에서 writer가 다시 읽은 bytes를 검증해야 한다. checkpoint, 원 raw/hourly cache, DEV prediction, Scratch prediction, 가상환경을 포함하지 않는다.

따라서 이 목록은 **이번 no-fit 분석의 재개에 필요한 원 입력 범위**이며 원 GPU 학습 실험 전체를 재개하는 backup이 아니다. 각 파일의 저장소 상대 경로를 보존하면 다른 Root에서 다시 판독할 수 있다.

## 6. 수행한 기술 검증과 한계

`python -m unittest discover ... -p test_inputs.py`의 18개 검사 모두 통과했다. 실제 Master manifest 및 enriched source fingerprint, 128개 첨부 계수, 동일 개수의 계수 중복·원 lambda 변경·seed 순서·TRAIN n 변경, 0/finite 부재/half-grid rounding, 실제 형식의 NPZ 정상 판독, SHA 변조, 같은 행 수의 시간 이동·target 1-bit 변경, 잘못된 role/customer/unit/job generation, float32 입력, nonfinite prediction, 월별 지원 변경, 누락 캐시, path escape와 transfer 제외 범위를 검사했다.

추가로 업로드된 최종 K5 compact ZIP의 **실제 264개 필요한 job spec/summary/bank manifest**를 직접 어댑터에 통과시켰다. scientific job fingerprint와 accepted audit/evaluation/calibration fingerprint가 모두 일치했다. K5의 전체 metadata 판독 경로도 cross-partition 완료 지점까지 확인했다. 이 추가 harness에서 ZIP에 없는 NPZ 존재/size와 공유 운영 소스 한 파일은 명시적 stub을 사용했으며, 실제 pointwise prediction을 읽었다고 간주하지 않는다.

이 환경에서 Windows PowerShell·사용자 PC의 Python 3.10·실제 저장된 22,032개 원 NPZ를 실행 검증하지 않았다. 현재 scratch에는 K3의 full runtime compact ZIP 또는 그 전체 runtime metadata가 없어 K3 전체 `inspect_sources` 경로를 실파일로 끝까지 실행하지 않았다. K3의 원 contract/source/계수/요약표와 원 구현 정의는 확인했다. 위 작은 fixture와 첨부 metadata 검사는 Linux의 Python 3.12.16, numpy 2.3.5, pandas 2.2.3 환경에서 수행했다. 사용자의 PC에서 Check와 Run이 원 파일과 배열의 최종 검증을 수행하며, 실제 실행은 원 numpy 1.26.4/pandas 2.2.3를 별도로 요구한다. 새 성능 결과는 아직 계산되지 않았다.
