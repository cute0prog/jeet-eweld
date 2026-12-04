# EWELD 주말 이관 준비: 소스 범위 점검

검토일: 2026-12-04 (사용자 한국 시각 기준). 실제 학습·예측 및 사용자 PC 접근은 수행하지 않음.

## 1. 실제 확인 가능한 자산

- 원본 ZIP: `project_sources/25-jeet_final_20260903_v2.zip`
- 크기 7,823,808 bytes; SHA256 `187a92e21b4d0b7a0fc7aa6a868a5d160f5eee20bba41a57c3e5aa418821fbfe`; 1,808 members.
- 최초 점검 시 현재 scratch에는 이번 개인-PC `installed_environment_freeze(1).txt`와 이미지 및 프로젝트 원고/원본 ZIP만 있었다. 이후 주 에이전트가 이전 B5 배포 ZIP을 정확한 SHA256으로 복구했고, 이 보고서는 그 안의 B2/B3 원형도 직접 검토했다.
- 원본 JEET ZIP의 member 이름에 `EWELD`가 들어간 파일은 0개. 원본 Stage01–18은 KEPCO 원 프로젝트이며 EWELD ETL 실행기를 직접 포함하지 않는다.
- 복구 B5 ZIP SHA256: `7cd0df0622c5c5e31a55ae8cbf93653e97068f77bbccd16fac05393ad58adb3c`; 복구 위치 `portable_weekend_work/recovered_b5/`. 원본 EWELD loader는 내부 `eweld_b2`에서 재사용할 수 있다. B5 runner 자체는 기존 accepted B2/B3/B4 자산을 전제로 하므로 새 개인 PC에서 그대로 실행하는 도구가 아니다. B5 실행 작업은 중단된 상태다.
- `code/vendor/jeet_original/`의 아래 6개 파일은 원본 ZIP 최상위 동명 파일과 **전부 byte-equal**임을 직접 확인했다: `config/stage07_adaptive_global.json`, `config/stage08_adaptation_shrinkage.json`, `src/jeet_final/__init__.py`, `src/jeet_final/stage07_adaptive_global.py`, `src/jeet_final/stage08_adaptation_shrinkage.py`, `stages/stage_08_training_worker.py`. 원본 constructor helper만 가져올 때 이 최소 집합을 provenance와 함께 사용 가능하다.

## 2. ‘모든 ML 모델’은 8종

원본 ZIP 최상위 `config/stage07_adaptive_global.json`의 `models`, `config/stage08_adaptation_shrinkage.json`의 `contract.models`, `src/jeet_final/stage07_adaptive_global.py::model_class()`가 같은 8개를 명시한다. ZIP 내부 `Scripts/...`의 과거 hotfix 복사본과 혼동하지 않고 최상위 파일을 기준으로 확인했다.

| 순서 | key | native NeuralForecast class | 원 local max_steps | 원 Global LR | 특이사항 |
|---:|---|---|---:|---:|---|
| 1 | dlinear | DLinear | 2000 | 0.001 | 개별 계열형 |
| 2 | nlinear | NLinear | 2000 | 0.001 | 개별 계열형 |
| 3 | tide | TiDE | 3000 | 0.0005 | 원 build_model의 scalar temporal-decoder layernorm 보정 유지 |
| 4 | tsmixer | TSMixer | 3000 | 0.0005 | `n_series`가 constructor에 들어가는 계열 의존 모델 |
| 5 | itransformer | iTransformer | 3000 | 0.0005 | `n_series` 의존; hidden128/heads8/layers2 |
| 6 | patchtst | PatchTST | 4500 | 0.0003 | patch24/stride12/layers3/heads8/hidden128/linearhidden256 |
| 7 | nbeats | NBEATS | 4000 | 0.001 | native 구조 사용 |
| 8 | nhits | NHITS | 4000 | 0.001 | blocks[1,1,1], MLP512, pool[2,2,1], frequency[4,2,1] |

Global의 원 adaptive cap 후보는 5000/7000/9000/10000이며, 기존 source의 기본 screening cap은5000이다. Local cap과 Global adaptive ceiling은 다른 정책이다. 이전 DLinear B5의 local2000→5000 비교를 ‘전체8모델의 확정 budget’으로 전용하면 안 된다. 현재 사용자는 B5를 중단하고 새 준비 흐름을 요청했다.

## 3. 재사용 가능한 실제 native 함수

### `src/jeet_final/stage07_adaptive_global.py`

- `model_class(model_name)`: 위8개 class map.
- `build_model(cfg, model_name, history, seed, max_steps, n_series, callbacks, alias)`: MAE/robust/native class, availability thresholds, batch·precision·GPU 설정, fixed StepLR2500/gamma0.5, num_lr_decays0을 구성한다. Constructor에 전달한/누락한 kwargs를 반환한다.
- `set_seed(seed)`: Python/NumPy/Torch/Lightning seed.
- `canonicalize_validation_bank`, `align_prediction_cutoffs`: 모델 출력 column 및 cutoff 대응 확인의 원 구현. EWELD에서는 승인 window와 정확한 key/target 대조가 별도로 필요하다.
- `load_panels_for_adaptive_job` 및 `resolve_paths`: 현재 그대로 호출하면 C드라이브 KEPCO cache·2024 validation·기존 approval을 요구한다. EWELD용 로더로 분리해야 한다.

### `stages/stage_08_training_worker.py`

- `load_compatible_anchor(model, state_path, allow_partial, minimum_fraction)`: 동일 shape의 parameter만 이식하고 transferred numel 비율과 누락/skipped key를 기록한다.
- 원 main은 TSMixer/iTransformer에만 partial transfer를 허용하며 minimum fraction0.5이다. Global156명과 cluster66/48/42명은 `n_series`가 달라질 수 있어 DLinear의100% strict-anchor 이식 규칙을 전체8모델에 그대로 강제하면 실패한다. Own best-state 복원은 strict=True를 유지한다.
- `install_l2sp`: 동일 원형의 anchor-energy normalized equal-tensor penalty. Alpha 선택/탐색은 engineering smoke와 별개이다.
- `install_explicit_batch_transfer`, `install_forward_device_guard`: native training/validation/inference device 일치 보조.
- `install_resumable_fit`: Lightning full checkpoint를 이용하는 native fit 경로.
- `make_best_state_callback`: monitor 기준 best state 선택.
- `prepare_external_fitted_neuralforecast`: 이미 로드한 모델을 `NeuralForecast.cross_validation(use_fitted=True, refit=False)`의 wrapper metadata와 연결한다. fit 호출이나 target 재학습을 하지 않는 원 helper.
- 기존 worker main: native `nf.fit(df=train_df,val_df=monitor_df)` → best strict restore → 고정 model state → `cross_validation(... use_fitted=True,refit=False,step_size=24)`. 다만 inputs와 config는 원 KEPCO Stage07 bank를 참조하므로 그대로 EWELD에서 실행할 수 없다.

## 4. 최소 테스트의 실제 작업 수

EWELD의 기존 K3을 유지하고 alpha 후보를1개로 고정한다고 가정한다. Seed는 우선42 하나, 이후 필요 시123/777을 추가한다.

| 단계 | 내용 | seed1개 기준 fit 수 | 의미 |
|---|---|---:|---|
| 환경/constructor |8개 import·constructor·GPU probe |0 또는 synthetic tiny probe | 실제 데이터 결과 아님 |
| 가장 작은 모델 확인 |8개 Global 모델을 각1회 짧게 학습 |8 | 적응·shrinkage pipeline 전체 통과는 아님 |
| 방법 경로 smoke |8개×[Global1+한 cluster의Scratch/FT/L2SP3] |32 | 모든 모델·방법 코드를 통과시키는 engineering smoke; K3 전체 실험 아님 |
| K3 전체 최소 pilot |8개×[Global1+3cluster×3method] |80 | seed42 기준 전체 local 조합 |
| 3seed 전체 |위80개×3seed |240 | 사용자 PC 시간/메모리 점검 후 장시간 실행 |

원 Stage08 smoke에는40 steps와 split별7일 제한이 존재하지만 모델 목록은4개다. 이번8개 모델 smoke 요구는 별도 portable engineering profile에서 명시적으로 확장해야 한다. 40/100-step smoke의 학습 상태를 final max_steps5000 결과와 섞거나 단순 이어 학습해 동일 실험으로 취급하지 않는다. Smoke 결과는 동작성 확인이며 모델 우열·최적 cap·최종 외부 검증 근거가 아니다.

## 5. 원본 데이터에서의 새 시작

최신 사진상 개인 PC에는 `D:\jeet_eweld\inputs\EWELD\Electricity Consumption`의 A/C/D 등 업종 tree와 `EWELD.zip`이 있다. V2 설치 후 입력은 `D:\jeet_eweld\eweld\inputs` 아래에 위치한다. A01/U1.csv 화면만으로 원 CSV header·unit·시간 해상도나 현재 전체 파일 무결성을 확정할 수 없다. 먼저 해당 PC에서 read-only inventory와 대표 header/schema, archive CRC, sector/file count, 날짜범위·중복/결측 요약을 생성해야 한다.

기존 EWELD 외부 검증은 manufacturing C와 train2018–2019/monitor2020H1/selection2020H2/H504→24/K3를 이용했다는 대화 기록이 있다. 모든 업종 A~S를 자동 편입하면 cohort·군집·전이 조건이 바뀌므로 새 실험 정책으로 명시해야 한다. 폴더이동만으로 전체 raw 업종을 이전 manufacturing 실험으로 처리하면 안 된다.

### 직접 확인한 자체 완결 raw ETL API

`eweld_b2.preparation.prepare_data(zip_path, run_dir, protocol=None, progress=None)`는 이전 B2/B3 준비 결과나 accepted audit를 요구하지 않는다. NumPy/pandas와 표준 라이브러리만으로 원본 raw부터 새 준비를 수행한다. `run_dir/preparation/` 아래에 쓰며, 인자 자체 이름이 `preparation`이면 그 폴더를 직접 사용한다.

```python
from eweld_b2.preparation import prepare_data, sha256_file
from eweld_b2.partitions import prepare_partitions

# normalized_zip 내부는 반드시 C/<division>/Uxxx.csv 구조
protocol = {
    "data": {
        "expected_zip_sha256": sha256_file(normalized_zip),
        "expected_zip_bytes": normalized_zip.stat().st_size,
    }
}
prepared = prepare_data(normalized_zip, new_run_dir, protocol=protocol,
                        progress=report_progress)
# 여기서 prepared['b1_mismatches']와 실제 cohort를 보고 fresh-data 수용 여부 판정
partition = prepare_partitions(new_run_dir, progress=report_progress)
```

이 호출은 새 아카이브의 실제 identity를 **명시적으로 기록**하는 새 준비이며, 예전 B1 ZIP의 identity를 충족했다고 주장하는 것이 아니다. 기본 데이터 ZIP identity는 SHA256 `4fbbfcd48dc308829bcfb348eb3896b71be0749f4a5e5ef3a2d9b79e91948dda`, 218,516,238 bytes로 고정되어 있으므로, 현재 전체 EWELD ZIP/정규화 ZIP을 그대로 기본값과 비교하면 실패한다.

### ZIP 경로 정규화가 반드시 필요함

원 parser는 CSV member 경로를 나누어 `len(parts)>=3 and parts[0]=='C'`인 항목만 읽는다. 따라서 `C/<division>/Uxx.csv`는 지원하지만 `EWELD/Electricity Consumption/C/...` 또는 `Electricity Consumption/C/...`는 인식하지 못한다. directory 입력 API도 없다.

개인 PC에서는 `Electricity Consumption/C` tree의 각 CSV byte를 그대로 읽어 새 로컬 derivative ZIP의 `C/<division>/Uxx.csv` member로 넣는 adapter가 필요하다. 원 CSV나 원 ZIP은 수정하지 않는다. 실제 original relative path → normalized member path, bytes, SHA256 및 original archive SHA256을 manifest에 기록한다. UID는 `U`+정수이며 중복 UID는 오류로 처리한다. 날짜·값 schema는 `Time`, `Value`; timestamp format은 `%Y-%m-%d %H:%M:%S`이다. 데이터 내용을 다시 직렬화하면 안 된다.

### 보존할 전처리 의미와 출력

- 제조업 C; canonical hourly grid는 2018-01-01부터 2022-01-01 직전까지.
- train 2018–2019, monitor 2020-01-01~2020-07-01 직전, selection 2020-07-01~2021-01-01 직전, test 2021.
- 15분 단위량은 interval electricity energy kWh; 시간당 값은 **서로 다른 정렬된 유한 quarter 네 개를 모두 갖출 때만 합산**.
- 공개된 값의 존재 mask를 사용하며 provider 원 관측 여부 mask와 동일하다고 주장하지 않음. 기본 결측 보간 없음; negative finite values는 유지하고 품질 진단에 보고.
- train/dev presence 각각95% 이상, 최대 absent gap168h, train W168 적합성. H504/h24, history presence479/504 이상, target24개 모두 존재, daily cutoff hour0.
- `hourly_pretest/`와 `hourly_test2021/` NPZ cache 분리, `members/Uxx.json`, `source_members.csv`, `cohort_candidates.csv`, `cohort.csv`, `W168.csv`, split별 `windows_*.csv`, 진단 window bank, `preparation_identity.json`, `preparation_summary.json`, `preparation_manifest.json` 생성.
- **원본 준비 과정 자체는 2021 raw 값과 품질/window-count 진단을 읽는다.** 모델 학습·예측·test error 계산은 수행하지 않는다. 따라서 ‘2021 접근 0’이라고 표현하면 안 되고, ‘2021 원본의 기계적 cache/품질 준비; 예측 및 성능 산출 0’이라고 기록해야 한다.

### 기존 B1 수치와의 대조는 별도 gate

`prepare_data()`는 아래 기대값과 다르더라도 `status='COMPLETE'`를 반환할 수 있다. `summary['b1_mismatches']`를 외부 wrapper가 검사하고 차이가 있으면 `DATA_REVIEW_REQUIRED`로 분리해야 한다. COMPLETE 자체를 기존 accepted cohort 동일성 증명으로 쓰면 안 된다.

| 지표 | 기존 B1 기대값 |
|---|---:|
| 제조업 CSV |245|
| presence cohort |157|
| W168 cohort |156|
| presence 통과 후 W168 제외 |U41|
| dev 공개값 전부0 cohort |16|
| test target 평가 가능한 고객 |153|
| test target 없음 |U123, U134, U245|
| test full daily24/primary window |51,360|
| test 공개값 전부0 진단 ID |U89, U117, U121, U209|

### training-only partition

`eweld_b2.partitions.prepare_partitions(run_dir, protocol=None, progress=None)`는 준비 summary와 train W168만 사용한다. 추가 원본 CSV/과거 B2 결과는 필요 없다. `candidate_k_order=[5,3,2]` 순서에서 **모든 cluster에20명 이상**인 첫 구조를 택한다. 기존 결과가 K3이었다는 이유로 K3을 강제하면 이 원형 함수의 protocol 검증이 거부한다. 이번 raw/ETL이 같으면 K3 재현을 기대할 수 있지만 결과를 미리 확정할 수 없다.

고정 파라미터는 mean-ratio W168 direct/no-row-z, SpectralClustering affinity `nearest_neighbors`, n_neighbors20, n_init20, assign_labels kmeans, random_state42. 계열 ID 최솟값 순서로 label을 canonicalize한다. seed123/777 및80%-floor subset 반복은 설명용 안정성 진단이고 K 선택에 쓰지 않는다. `partition/partition_summary.json`에 `READY` 또는 `STRUCTURE_BLOCKED`, selected_k, cluster_sizes, assignments, artifact hashes를 기록한다.

### 재개와 PC 이동

준비 fingerprint에는 archive SHA/bytes, data protocol, preparation.py SHA, NumPy/pandas 버전이 들어가며 **입력 절대경로는 포함되지 않는다**. 절대경로는 summary의 provenance뿐이다. artifact lookup은 relative path로 되어 있다. 따라서 동일 정규화 ZIP과 완성 preparation tree를 복사하고 코드/환경 버전을 맞추면 D드라이브에서 office로 이동해도 경로 때문에 identity가 바뀌지 않는다. 반대로 같은 CSV를 다른 ZIP metadata/order/compression으로 재압축하면 archive SHA가 달라지므로 기존 준비와 같은 fingerprint가 아니다. deterministic ZIP을 만들거나 생성된 ZIP 자체를 함께 복사해야 한다.

완료 준비는 모든 artifact 해시 검증 후 재사용한다. 중단 준비는 customer별 shard fingerprint와 artifact 해시가 맞는 것만 재사용한다. 다른 identity가 같은 출력 폴더를 점유하면 덮어쓰지 않고 오류를 낸다. `progress` callback 인자는 문자열이 아니라 stage/customer/processed/total/elapsed를 담은 dict다.

원 B2 atomic writer는 고정 `.tmp`와 `os.replace`를 사용하며 재시도 정책이 없다. 사용자 PC 파일 검사 프로그램의 일시적 sharing/access deny를 고려해 portable wrapper는 단일 실행 lock과 제한적인 atomic I/O retry를 구현하고 wrapper SHA를 provenance에 추가해야 한다. 모델 오류를 파일-lock 오류로 간주해 무한 재학습하는 방식은 피한다.

## 6. 전체8모델 EWELD 지원과 현재 검증 범위는 다름

| 소스 구성요소 | 직접 검증한 지원 | 주말 도구에 그대로 쓸 수 있는 범위 |
|---|---|---|
| 원 JEET `model_class/build_model` |8개 native constructor|동일 원본 builder 기반 import/constructor/device engineering check|
| B2 `training.MODELS` |DLinear, NHITS|masked daily approved window 기반 두 모델; 임의8개/40step 확장 불가|
| B3 `NativePredictor` |DLinear만|기존 DLinear training state의 엄격한 추론 검증|
| B5 runner |기존 DLinear/B2/B3 authority 전제|fresh PC의8모델 전체 runner로 사용 불가|

B2 `effective_fit_config()`는 DLinear Global5000/Local2000, NHITS Global9000/Local4000 및 alpha1e-4/0.1을 명시적으로 고정한다. spec에서 다른 max_steps를 넘기면 거부한다. 따라서 40/100-step8모델 smoke에 `train_job()`을 그대로 호출할 수 없다.

B3 `NativePredictor`는 `spec['model']=='dlinear'`, constructor `neuralforecast.models.dlinear.DLinear`, non-recurrent/non-multivariate, 학습 parameter4개·numel24,240, native H504→24 window shape를 검사한다. whitelist만8개로 바꾸거나 parameter 검사를 제거해 전체모델 추론이 검증되었다고 할 수 없다. 특히 TSMixer/iTransformer의 multivariate customer axis와 transfer shape가 추가 설계 대상이다.

이번 주말 준비 패키지에서 즉시 신뢰성 있게 제공할 수 있는 범위는 **Git/폴더/bootstrap, dependency·8constructor 검사, 원 raw부터 재현 가능한 ETL/partition, 체크포인트/결과 이관 규칙**이다. 실제 모든8모델의 EWELD fit→selection calibration→test 평가를 끝까지 수행하려면 모델별 native inference/window target 일치·transfer 진단·calibration audit를 갖춘 별도 runner 구현/시험이 남는다. 실제 native 학습을 수행하지 않은 상태에서 ‘8모델 전체 실험 도구 완성’이라고 표기하면 안 된다.

## 7. 개인 PC 환경 문서의 확인 범위

첨부 freeze는 neuralforecast3.1.9, pytorch-lightning2.5.6, torch2.5.1+cu121, numpy1.26.4, pandas2.2.3, scipy1.14.1, scikit-learn1.7.2, pyarrow18.1.0을 기록한다. 이는 기존 B3/B5 핵심 pin과 일치한다. 다만 freeze만으로 실제 Python 실행파일 경로·Python3.10.10 여부·NVIDIA GPU/driver/VRAM·CUDA available·실제8모델 constructor 성공을 입증하지 않는다. 이 항목은 V2 전용 환경 생성 뒤 PowerShell Preflight로 확인한다.

## 8. 휴대 가능한 구조의 최소 원칙

Git에는 source/config/scripts/docs/tests와 작은 run manifest만 두고 raw/cache/prediction/checkpoint/venv/results는 Git 추적에서 제외한다. 실제 run identity는 source commit·실험 profile·seed·data-content manifest·software/runtime fingerprint를 기록한다. PC 이름/절대경로는 provenance이되 artifact lookup은 공통 root 기준 상대경로로 한다. 완성된 job 경계에서 이관하는 것이 기본이며 중간 checkpoint의 다른GPU/드라이버/배치 조건에 걸친 bit-exact 재개를 약속하지 않는다. 단일GPU 작업 동시성1을 유지한다.

주말 engineering smoke와 월요일 장시간 production/pilot을 분리된 run/profile로 관리한다. 주말의 host 확인·source 수정을 Git commit으로 고정하고, office는 clone/pull 후 같은 commit·data manifest를 확인한다. Venv는 복사하지 않고 target PC의 환경을 검증·재현한다. 데이터와 완료 run은 별도 파일 복사/해시 검증으로 이전한다. 정상 종료·해시 검증된 완료 job은 재사용하되 경로가 바뀌었다는 이유만으로 모델을 다시 학습하지 않는 구현이 필요하다.

## V2 포장 위치

이 문서의 초기 조사 경로는 제작 작업공간에서 사용한 증거 위치다. 설치 후 원형은 eweld/code/vendor 아래에, 그 바이트 SHA256은 eweld/SOURCE_PROVENANCE.json에 기록된다. V1에서 V2로 경로만 옮긴 원형 9개 파일의 바이트는 동일하다. 실제 사용자 원격 HEAD/설치/GPU는 이 소스 검토로 확인되지 않으며 로컬 설치·Preflight 결과가 필요하다.
