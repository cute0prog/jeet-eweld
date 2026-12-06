# 계산·실행 계약·보정/평가 연결 검토

## 검증 범위와 결과

이 기록의 시험은 작은 합성 배열, 합성 고객 ID, 임시 prediction-bank 파일 및 함께 포함된 원 소스의 함수/설정에 대한 검사다. 실제 EWELD 값을 읽거나 신경망을 학습하지 않았다. Windows PowerShell, CUDA 실행 또는 실제 실험 완료를 이 결과로 주장하지 않는다.

`STATISTICS_PROTOCOL_EVALUATION_REVIEW.json`과 동일 이름의 콘솔 기록에 60개 시험의 PASS, 실패 0, 오류 0, skip 0 및 검사한 파일의 SHA256을 기록했다. 별도로 240개 합성 job specification을 실제 `runtime.effective_fit_config`에 전달하여 cap/LR/alpha/batch/MONITOR/checkpoint/thread 값의 일치를 확인했다. 이 추가 검사는 모델 생성·적합 없이 설정 해석만 확인했다.

## 실행 계약

`protocol.py`의 `default_settings`와 `EXECUTION_CONTRACT_TEMPLATE.json`은 동일하다. template은 로컬 Shape/Smoke 측정과 최종 Freeze가 완료됐다는 기록이 아니다. 현재 장비의 `auto` 장치는 측정 후 `gpu` 또는 `cpu`로 확정해야 실제 job을 만들 수 있다.

Master의 8모델 cap/alpha 표와 실제 Stage07/Stage08의 LR, MONITOR 주기, early stopping 및 cap과 독립적인 StepLR(2500, 0.5)을 검사했다. Scratch의 원 LR 배수는 1.0, FT/L2-SP는 0.2이다. 이번의 작은 batch와 4개 CPU thread는 명시한 실행 구체화이며 원 논문의 batch 표라고 부르지 않는다. 각 모델 안에서는 Global과 모든 local에 같은 batch profile을 적용한다.

Sampler는 기존 univariate 고객 epoch 순열을 유지하고, 마지막 작은 series batch도 보존한다. 고객 순열은 `(seed, series_epoch, 126734)`, 창 추출은 `(seed, optimizer_global_step, 813417)`로 재구성한다. 다변량 panel의 합집합 origin 추출은 `(seed, optimizer_global_step, 20261205)`를 사용하고 모든 고정 channel을 유지한다. 이 정의와 실제 NumPy 등 package 버전이 상태의 근거에 포함된다.

Job fingerprint는 실제 데이터 값/mask/window digest, 원 소스, package/Python 버전, 모델/방법/seed/고정 ID 순서, cap/alpha/LR/batch/스케줄/anchor SHA와 기술시험 여부에 의존한다. 경로 이동, 로그 시각, 호스트 이름, 현재 여유 GPU 메모리는 scientific fingerprint를 바꾸지 않는다. 같은 개수 또는 파일명만으로는 데이터 identity를 만들 수 없다. 실제 데이터/소스/anchor/version/order 변경과 Smoke→본 실험 전환은 별도의 identity가 된다.

## 보정과 통계 정의

수축의 원 기준은 Stage08/B3의 **O1**이다. 같은 군집과 seed 안의 모든 DEV target 행의 MAE를 구한 후 seed를 동일 가중한다. B4에서 검토한 O2 고객 동일 가중 목적을 기본 정의로 바꾸지 않았다. 시험에서는 고객별 창 수가 다를 때 O1과 O2가 다른 선택을 만드는 경우를 확인한다.

FT와 L2-SP는 각각 별도 DEV 예측으로 `0:.05:1`을 보정한다. 최소 MAE×1.001 이내의 가장 작은 lambda를 선택하고, 최솟값이 0이면 정확히 0인 후보만 사용한다. hierarchy는 선택된 Fixed 예측의 percentage-point gain, 유한 seed의 양의 gain 빈도, sample SD(ddof=1; 유한 seed가 하나면 SD=0), 실제 local TRAIN 업체 수와 n0=75를 사용한다. .05 반올림은 원 Python `round` 정의와 같다. 함께 포함한 원 `hierarchical_lambda` 함수를 AST로 추출한 16개 입력 조합에 대해 값이 일치한다.

L2-SP 원 소스의 정규화는 각 적용 parameter tensor에 대해 `mean((parameter-anchor)^2)/(mean(anchor^2)+1e-8)`를 계산한 뒤 tensor 간 평균하는 방식이다. 서로 다른 tensor를 한꺼번에 합산한 에너지 비율로 바꾸지 않는다.

최종 지표는 고객·seed별 metric을 계산하고 같은 3개 seed metric의 평균을 만든 뒤 고객을 동일 가중한다. 예측을 먼저 seed 평균한 ensemble이 아니다. Global MAE=0의 상대 gain은 NA로 보존하며, 해당 고객의 절대 MAE/RMSE/sMAPE와 harm 정보는 유지한다. sMAPE의 0/0=0, 유한 음수/0 보존, negative<0와 severe≤−5% 경계를 시험했다.

## 보정/평가 파일 연결

`evaluation.py`는 다음 함수를 제공한다.

- `calibrate_run(prepared, run_dir, job_index, models=MODELS, technical_only=False, expected_seeds=SEEDS, cluster_subset=None)`
- `evaluate_development_smoke(prepared, run_dir, job_index, calibration)`
- `evaluate_run(prepared_allow_test_true, run_dir, job_index, calibration, models=MODELS, expected_seeds=SEEDS)`

이 함수들은 이미 만들어진 prediction bank를 읽는다. worker 호출, 새 학습, 새 추론, 군집 재적합은 하지 않는다. 각 bank의 role/input digest/channel 순서와 원 품질 support를 확인한 뒤, 각 고객 NPZ의 checksum, unit, job, origin, 원 target 값을 확인한다. 내부 role이 다르지만 checksum을 다시 기록한 합성 파일도 거부한다.

실패·미완료 모델은 원 support에 남고, 최종 8×8=64행과 12개월 support가 유지된다. 누락 seed가 있는 행의 primary 지표는 null이다. 다른 모델·고객·seed를 제외하여 좋은 공통부분만 남기지 않는다. 24h/168h seasonal-naive의 unavailable donor는 별도 mask와 paired subset으로 기록하며 신경망의 primary support를 줄이지 않는다.

구조적 Global fallback은 같은 모델·seed의 Global 연결을 명시해야 하고, 실제 local 학습 완료로 계산하지 않는다. 실제 TRAIN n=0을 기록하며 모든 해당 예측은 정확히 Global이다. 합성시험에서 DEV 창이 없는 군집 구성원이 있어도 이 구조적 상태와 품질 결측을 혼동하지 않는지 확인했다. `IMPORTED_VERIFIED`는 확인된 완료 상태로 처리하되, 이번 평가가 새 학습을 수행했다고 기록하지 않는다.

Smoke는 seed42, cluster0, DEV 첫 고정 7일만 평가한다. 완료되면 연결시험 status는 COMPLETE이지만 `technical_only=true`, `primary_complete=false`이고, 64행 모두 기술시험임을 표시한다. 기술시험 보정계수를 본 평가에 사용할 수 없다.

보정계수는 생성 당시 fit fingerprint/best-state SHA와 DEV bank manifest에 묶인다. 이를 바꾸면 해당 Fixed/Hierarchical 셀을 이용할 수 없게 표시하며, TEST를 이용해 계수를 다시 선택하지 않는다.

핵심 산출은 `calibration/CALIBRATION.json`, coefficient/grid/support/lineage CSV와 `evaluation/SUMMARY_64.csv`, `evaluation/METRICS.json`, 고객·seed·군집·월 metric, coverage, seasonal paired 표, bank audit 및 support JSON이다. CI/p값은 생성하지 않는다.
