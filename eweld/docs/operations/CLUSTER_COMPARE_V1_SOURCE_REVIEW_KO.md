# 원본 JEET 클러스터링 구현 검토 — EWELD 비교 도구용

검토일: 2026-12-05 KST. 이 문서는 원본 코드와 현재 원고·방법 근거 문서를 읽고 작성한 분석 기록이다. EWELD 원자료에 대한 실제 분류를 수행한 결과가 아니다.

## 1. 이번 비교에 사용할 세 기법

현재 원고의 최종 세 partition은 다음과 같다.

| 원논문 partition ID | 역할 | 입력 / 변환 | 명시된 estimator 설정 |
|---|---|---|---|
| spectral_nn_k05 | 원논문 primary | W168 mean-ratio 그대로 | SpectralClustering, K=5, affinity=nearest_neighbors, n_neighbors=20, assign_labels=kmeans, n_init=20, random_state=seed |
| z_kmeans_k05 | alternative | W168 각 업체 행을 z-normalize | KMeans, K=5, n_init=50, max_iter=1000, algorithm=lloyd, random_state=seed |
| kmedoids_correlation_k05 | alternative | W168, correlation distance | 프로젝트 자체 alternating K-medoids, K=5, n_init=5, max_iter=100 |

직접 근거는 현재 보충 Methods S3.2–S3.6 (`10-SUPPLEMENTARY_METHODS_REPRODUCIBILITY_V1-1-.md` 92–162행)와 Methods Evidence Pack C03–C06 (`18-MANUSCRIPT_METHODS_EVIDENCE_PACK_v2-1-.md` 146–240행)이다. 이 세 기법은 초기 Stage06D의 KMeans / Ward / diagonal GMM 후보 3종과 다르다.

원래 final Stage06E의 seeds는 [42, 123, 777, 2024, 2025]이다. 각 seed의 타 seed 대비 평균 ARI가 가장 높은 것을 대표 run으로 삼으며, 완전 동률이면 숫자가 작은 seed를 선택한다. 구현은 `max(seeds, key=lambda s: (means[s], -s))`이다. 예측오차, 군집별 업체 수가 가장 큰 seed, silhouette가 가장 큰 seed로 대표를 고르지 않는다.

## 2. 사용자의 K3 → 큰 군집 재분할 → 총 K5 기억에 해당하는 코드

초기 `src/jeet_final/clustering.py`의 `cluster_profiles`(184–241행)에 실제로 큰 군집을 하위 분할하는 설계가 남아 있다.

1. W168 mean-ratio matrix에 컬럼별 StandardScaler를 적용한다(196행).
2. macro K를 2~10에서 후보 평가한다(199–201행).
3. 가장 큰 macro cluster 비중이 설정 한도 0.75를 넘으면 그 cluster만 뽑는다(205–211행).
4. sub K=2~6 후보를 평가하여 고른 뒤 해당 cluster 안에서만 KMeans를 다시 실행한다(213–221행).
5. 총 cluster 수는 `macro_K - 1 + sub_K`가 된다. 따라서 macro K3에서 한 cluster를 세 부분으로 나누면 총 K5가 된다. 코드는 K3나 K5를 필수 고정하지 않는다.

초기 `config/final_experiment.json`은 min_cluster_size=10, max_largest_share=0.75, 10 seeds([42,123,777,2024,2025,7,17,314,2718,10007])를 사용한다. 초기 대안은 row-z KMeans(n_init=100)와 KShape(n_init=10)였다(226–240행). 원본 `_select_k`는 조건 미충족 시 최소 크기를 절반으로 완화하고 다시 전체 후보로 fallback하는 코드도 갖고 있다(167–176행). 이 완화 동작은 현재 EWELD 최소 업체 수 20의 기준에 자동 이식하면 안 된다.

이 초기 구현은 최종 원고의 spectral / row-z KMeans / correlation K-medoids 세 기법과 구별해야 한다. 사용자의 과거 하위 분할 기억 자체는 코드로 확인되지만, 그것을 최종 primary spectral partition의 생성 과정으로 설명하면 틀린다.

추가로 Stage06E의 `refined_bisect_sse/size`는 또 다른 후보이다. `k5_partition_bank.py` 339–390행은 K1 전체 집단에서 시작하여 큰 SSE 또는 큰 크기의 군집을 KMeans K2로 반복 분할해 target K에 도달한다. 기존 K3 labels를 받아서 두 번만 분할하는 구현이 아니다. 최종 세 기법은 기존 K3 labels를 사용하지 않고 같은 sealed W168 matrix 전체에 직접 K5를 적합한다.

## 3. 원본 구현의 정확한 세부 사항

### W168

`w168_cluster_profiles.py` 304–387행은 2023 source-stable 실제 관측값만으로 업체별 요일×시간 슬롯 평균을 만든다. 월요일=0, 일요일=6이다. 533–535행은 168개 slot mean의 산술평균을 denominator로 사용하여 각 slot mean을 나눈다. 이 normalization은 row-z normalization이 아니다. 541–544행은 모든 168 슬롯의 유효성, 양의 mean scale, finite 값을 검사한다. 원논문 미래 2024/2025 값이나 예측오차를 profile에 사용하지 않는다.

EWELD에서는 원논문 연도 2023을 그대로 강제할 것이 아니라, 이미 동결된 EWELD의 train 2018–2019 W168 matrix와 같은 업체 모집단을 재사용하는 것이 현재 비교 목적에 맞다. 이 부분은 외부 자료로의 명시적 adaptation이며 원논문 연도를 재현했다는 주장이 아니다.

### Z KMeans

`k5_partition_bank.py` 259–262행의 `row_z_normalize`: 각 행 mean, NumPy std(default ddof=0). std<1e-12면 denominator를 1.0으로 대체한다. `fit_method` 530–544행에서 명시 설정으로 KMeans를 호출한다. tolerance, init 등의 생성자 기본값을 원연구가 명시 고정한 것처럼 덧붙이지 않는다.

### Correlation K-medoids

`kmedoids_alternate` 410–455행은 sklearn-extra가 아닌 프로젝트 자체 코드이다.

- pairwise_distances(x, metric='correlation') 전체 matrix를 계산한다.
- nan=0.0 / posinf=2.0 / neginf=0.0으로 nonfinite 값을 치환한다.
- `_kmedoids_plus_plus`(393–407행) 초기화와 `default_rng(seed + init * 7919)`를 사용한다.
- 가장 가까운 medoid에 할당한 뒤 각 cluster 내부 거리 합이 최소인 관측을 새 medoid로 고른다.
- empty cluster에서는 기존 medoid 집합으로부터 가장 먼 관측을 대체 medoid로 쓴다.
- n_init=5 중 총 assigned correlation distance가 최소인 restart를 선택한다.

EWELD audit는 constant/near-constant W168 행과 비유한 correlation pair 수를 노출해야 한다. 원본 치환 동작 때문에 이 사실을 숨기거나 단순 finite 결과만으로 distance 품질을 보증하면 안 된다. 이 검토는 업체를 임의로 제거하라는 뜻이 아니다.

### Spectral

`fit_method` 545–555행은 W168 matrix에 추가 transform 없이 SpectralClustering을 적용한다. n_neighbors는 그대로 20이고 자동 min(n-1,20)으로 바꾸지 않는다. 명시하지 않은 eigensolver 등의 defaults를 새로운 명시 연구설정으로 간주하지 않는다.

### Labels / 대표 run / metrics

`fit_method`는 원래 W168 matrix에 PCA1(random_state=0)의 방향을 계산한 뒤 각 군집 centroid 투영값 순서로 cluster ID를 canonicalize한다(265–291행, 604–610행). 숫자가 같은 cluster ID가 다른 partition에서도 같은 업체 집합을 뜻하지 않는다. partition 사이에는 company ID에 정렬한 교차표와 ARI/NMI를 사용해야 한다.

`seed_pairwise_stability` 629–648행이 위 대표 seed 규칙을 구현한다. Stage06E 03은 80% subsampling, 5 repeats, seeds [31415,27182,16180,14142,17320]으로 공통 관측의 ARI를 계산한다(1113–1184행). 원본 minimum_overlap=100은 1289 모집단을 위한 값이므로 현재 EWELD에 그대로 넣으면 일부 80% sample pair가 평가되지 않을 수 있다. 외부 비교에서 조정한다면 값과 이유를 독립적으로 기록하고, 원래 안정성 절차와 완전히 동일했다고 주장하지 않는다.

`k5_partition_bank_finalize.py` 221–233행의 aligned silhouette는 spectral에 raw W168 Euclidean, z KMeans에 row-z Euclidean, medoids에 W168 correlation 거리를 쓴다. 세 수치를 동일 거리에서 산출한 하나의 순위로 간주하면 안 된다. 공통 W168 Euclidean silhouette와 각 기법에 맞춘 silhouette를 별도 열로 두면 해석이 쉽다.

## 4. 직접 호출 및 의존성

`k5_partition_bank.py`는 자체 프로젝트 모듈을 import하지 않는다. 표준 라이브러리, NumPy, pandas, matplotlib, SciPy, scikit-learn이 있으면 import 가능하다. tslearn은 kshape/softdtw branch 안에서만 lazy import하므로 이번 세 기법에는 필요 없다.

직접 사용 진입점은 다음이다.

`fit_method(method, k, seed, x, cfg)`

여기서 cfg는 `methods` 아래의 해당 기법 설정만 있으면 이 함수의 세 branch 호출에 충분하다. 전체 CLI/stage01는 original population=1289와 forecast=666, 원본 Windows 경로, original approval 파일 등 추가 contract를 요구하므로 EWELD에서 실행하지 않아야 한다. 코어 fit 함수만 unchanged vendoring하여 별도 EWELD input adapter에서 호출할 수 있다.

## 5. 원본 / nested package 일치 확인

원본 ZIP SHA256: `187a92e21b4d0b7a0fc7aa6a868a5d160f5eee20bba41a57c3e5aa418821fbfe`.

아래 root 파일과 대응 nested `Scripts/jeet_stage06.../` 파일은 byte-for-byte 동일함을 확인했다.

| 파일 | SHA256 |
|---|---|
| src/jeet_final/k5_partition_bank.py | 408a1572ade3a3909f169e8b08e6959ca429f2ce14b5b4d6e0dc9925ce3b2987 |
| src/jeet_final/k5_partition_bank_finalize.py | 798513ff7c14b433934ae4dacf23876c1ccbffc47c2f0a5244868208259b3d58 |
| src/jeet_final/w168_cluster_profiles.py | 672bae3e76ffcb19388b1d3b0809a95eee41f0cba3633a02889652724df82280 |
| config/stage06e_k5_partition_bank.json | c9fb13fb67c9a69d49082b96a32b1e50a326db8c81778ef23ab857556a2c5479 |
| config/stage06e05_finalize_partition_bank.json | 04f58b791bf6484c2173ebe778c360a1c61cc5f4013e3988807b36fa9014e870 |

검토한 전체 발췌본은 제작 검토 기록에 보존했다. 이 배포본에는 실행에 필요한 원본 `eweld/code/vendor/jeet_stage06e/k5_partition_bank.py`와 `eweld/configs/source_reference/stage06e_k5_partition_bank.json`을 수정 없이 포함했다. 원본 hash는 위 표 및 source manifest에 기록했다. 원본 archive에는 결과가 아닌 역사적 코드·패치도 함께 있어 파일의 존재를 그 기법의 최종 채택이나 실제 실행 증명으로 취급하면 안 된다.

## 6. 이번 결과의 해석 경계

- 사용자가 언급한 최소 18개가 실제 비교 결과에서 확인되면 '최소20 충족'으로 처리하지 않는다. 18을 20과 동등하게 통과 처리하거나 다른 업체를 옮겨서 맞추지 않는다. 실제 group별 수와 20 미달 표시를 유지하고 main이 예외 허용/다른 기법/K3 유지 등을 검토할 수 있게 한다.
- 원래 1289 preclustering 모집단의 population min80 같은 gate는 외부 156업체에 직접 이식할 수 없다. 같은 숫자 20도 초기 min10 완화의 산물이 아니라 현재 main의 별도 외부 기준이다.
- 비교분류만 수행하면 분류의 크기, 편중, profile, seed 안정성, 업체 재배치 차이를 볼 수 있다. 예측 성능이 clustering 기법에 거의 영향받지 않는다는 주장을 새 EWELD에서 검증한 것은 아니다.
- 최신 원고 4.2/4.3 및5.4는 procedure-level robustness를 보이지만 완전 clustering invariance를 주장하지 않는다. Unshrunk TSMixer는 z-KMeans에서 개선근거가 없고 correlation-medoid에서 악화한 예외도 남겨 둔다. Shrinkage의 대안 partition 대비 frozen-global 개선이 유지되었다는 의미와 구별한다.
- 이번 external 후보를 고를 때 2021 시험 예측오차를 읽거나 기존 B3 시험 성적에 따라 ranking을 정하면 안 된다. 공통 train W168의 구조·안정성만 정리하고 결정은 main 검토로 남긴다.
