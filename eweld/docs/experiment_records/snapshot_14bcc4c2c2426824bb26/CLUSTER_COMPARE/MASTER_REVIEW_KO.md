# EWELD 세 클러스터링 기법 비교 — Master 검토용

**세 기법의 K5 업체별 분류를 완료했습니다. 최종 기법·K 선택과 최소 업체 기준의 예외 승인은 아직 하지 않았습니다.**

- 실행 상태: `COMPARISON_COMPLETE_PENDING_MASTER_REVIEW`
- 무결성 audit: `PASS`
- 다음 단계: `MAIN_SELECTION_PENDING`
- 생성 시각(UTC): 2026-12-04T23:45:39+00:00

## 1. 동일 조건과 현재 기준

고정된 pretest 업체 156개를 동일 순서로 사용했습니다. 업체 선정은 기존 준비 절차의 훈련/개발 구간 presence 기준을 이미 적용한 결과이며, 이번 군집화에 들어가는 전력 특징은 2018-01-01 이상 2020-01-01 미만의 W168입니다. 업체 선정까지 훈련 구간만 사용했다는 뜻은 아닙니다.

현재 활성 partition은 K3, 업체 수 `{'0': 66, '1': 48, '2': 42}`입니다. 이 자료는 새 비교 결과이며 현재 K3 partition이나 CURRENT_PREPARATION 포인터를 갱신하지 않습니다. 기존 파일 전후 확인은 AUDIT.json을 보십시오.

## 2. 대표 seed42의 K5 비교

| 기법 / seed42 | C0 / C1 / C2 / C3 / C4 | 최소 | 최대 | 최대 비중 | 모두 20 이상 | 공통 W168 silhouette |
| --- | --- | --- | --- | --- | --- | --- |
| spectral_nn | 41 / 41 / 36 / 18 / 20 | 18 | 41 | 26.3% | 미충족 · 예외 미승인 | 0.1726 |
| z_kmeans | 14 / 12 / 19 / 20 / 91 | 12 | 91 | 58.3% | 미충족 · 예외 미승인 | 0.0205 |
| kmedoids_correlation | 18 / 8 / 16 / 16 / 98 | 8 | 98 | 62.8% | 미충족 · 예외 미승인 | -0.0001 |

각 행의 C0~C4는 해당 방법 안의 번호입니다. 다른 방법의 같은 번호가 같은 업체 집합이라는 뜻은 아닙니다. 업체별 대조는 `tables/customer_memberships_seed42.csv`를 사용하십시오.

**최소20 기준은 변경하지 않았습니다.** 18~19는 경계 사례로 표시할 뿐 합격이 아닙니다. 모든 업체를 유지했고, 균형을 맞추기 위한 업체 이동·제외·군집 합치기·좋은 seed 재선택은 하지 않았습니다. 최소20을 충족하지 못한 후보를 채택하려면 Master가 사유와 예외를 별도로 기록해야 합니다. Audit PASS는 실행과 무결성 확인을 뜻하며 최소20 미충족 후보의 승인으로 해석하면 안 됩니다.

![군집 크기 비교](figures/primary_cluster_sizes.png)

## 3. 원본 알고리즘과 이번 비교의 차이

최종 논문의 세 기법인 `spectral_nn_k05`, `z_kmeans_k05`, `kmedoids_correlation_k05`의 원본 Stage06E `fit_method`를 수정 없이 호출합니다. Spectral은 mean-ratio W168에 NN20/n_init20을 사용하고, z K-means만 업체 행별 z 변환 후 n_init50/max_iter1000을 사용합니다. Correlation K-medoids는 원 소스의 자체 구현(n_init5/max_iter100)입니다.

초기 소스의 큰 군집 재분할 절차도 확인했습니다. 그러나 최종 원고의 세 기법은 모두 직접 K5 적합이며, 이번 결과를 K3 군집의 경계를 보존한 하위 분할 결과라고 부르지 않습니다. 초기 코드의 KShape 대안 역시 이번 실행 대상이 아닙니다. 상세 계보는 제공 도구의 CLUSTER_COMPARE_V1_SOURCE_REVIEW_KO.md에 있습니다.

이번 대표 결과는 seed42로 사전 고정하고 123·777을 안정성 진단으로 계산했습니다. 원 Stage06E의 5 seeds(42·123·777·2024·2025) 및 평균 pairwise ARI 최대 대표선정 절차와 다릅니다. 따라서 원 알고리즘을 외부 자료에 적용한 비교이며 원래 1,289개 업체/2023년 전체 실험 프로토콜의 완전 재현은 아닙니다. 80% subsampling 안정성은 이번에 실행하지 않았습니다.

## 4. Seed 안정성

| 기법 | 완료 seed 수 | seed 쌍 | 평균 ARI | 최소 ARI |
| --- | --- | --- | --- | --- |
| spectral_nn | 3 | 3 | 1.0000 | 1.0000 |
| z_kmeans | 3 | 3 | 0.9498 | 0.9251 |
| kmedoids_correlation | 3 | 3 | 0.8429 | 0.7776 |

ARI는 군집 번호를 바꿔도 같은 업체 분할이면 같은 값을 줍니다. 1은 동일 분할이며 무작위 분할의 기대값은 0 부근입니다. 모든 쌍은 `tables/seed_pairwise_ari.csv`에 있습니다. seed 안정성만으로 표본 교란 안정성이나 예측 성능 강건성을 증명하지 않습니다.

## 5. 방법 간 업체 배치 차이

| partition A | partition B | ARI | NMI |
| --- | --- | --- | --- |
| current_k3_reference | spectral_nn_k05 | 0.5272 | 0.6390 |
| current_k3_reference | z_kmeans_k05 | 0.1526 | 0.2859 |
| current_k3_reference | kmedoids_correlation_k05 | 0.1514 | 0.2775 |
| spectral_nn_k05 | z_kmeans_k05 | 0.0780 | 0.3007 |
| spectral_nn_k05 | kmedoids_correlation_k05 | 0.0705 | 0.2840 |
| z_kmeans_k05 | kmedoids_correlation_k05 | 0.8546 | 0.8258 |

첫 세 K3 대조는 현재 기준과의 차이를 설명합니다. K5 방법 간 세 쌍은 같은 K에서 분류법 차이를 보여줍니다. NMI는 우연 일치를 보정하지 않은 지표이며 ARI와 함께 해석합니다. 세부 교차표는 `tables/pairwise_crosstabs.csv`입니다. 높은 일치도도 미래 예측 성능의 동일성을 보장하지 않습니다.

## 6. 공통 공간과 방법별 분리도

| 기법 | 방법별 공간/거리 | 방법별 silhouette | 정의 불가 사유 |
| --- | --- | --- | --- |
| spectral_nn | euclidean_w168 | 0.1726 | 없음 |
| z_kmeans | euclidean_row_z | 0.2652 | 없음 |
| kmedoids_correlation | correlation_w168 | 0.4480 | 없음 |

2절의 공통 silhouette는 모든 방법에 원 mean-ratio W168와 Euclidean 거리를 사용했습니다. 위 방법별 점수는 다른 공간/거리를 사용하므로 숫자만 나열해 최고 기법을 자동 선정하지 않습니다. 분리도·규모 균형·안정성·전력 패턴의 해석 가능성을 함께 검토하십시오.

![원 W168 군집 평균](figures/w168_cluster_mean_profiles.png)

## 7. 기하학 및 원본 동작 진단

- flat/near-flat profile 수(std < 1e-12): 0
- 해당 업체: []
- correlation distance 비유한 항목 수: 0
- Spectral NN20 연결 성분 수: 1
- 연결 성분별 업체 수: [156]

원본 K-medoids는 비유한 correlation distance를 nan→0, +inf→2, -inf→0으로 바꿉니다. 이번에도 그 동작을 유지하고 영향받는 업체·거리 수를 공개합니다. 이 경우 해당 기법의 해석상 제한을 Master가 검토해야 합니다. 정의되지 않는 silhouette를 유리한 숫자로 바꾸지 않습니다. 상세는 `diagnostics/geometry.json`입니다.

## 8. 기존 K5 시도와 재계산 대조

기존 준비 과정은 선택된 K3의 업체별 label만 저장했습니다. K5는 아래 시도 통계가 있는 경우 이를 비교합니다.

```json
{
  "k": 5,
  "random_state": 42,
  "cluster_sizes": {
    "0": 41,
    "1": 36,
    "2": 20,
    "3": 41,
    "4": 18
  },
  "minimum_cluster_size": 18,
  "maximum_cluster_size": 41,
  "maximum_cluster_fraction": 0.26282051282051283,
  "max_to_min_cluster_size_ratio": 2.2777777777777777,
  "min_size_passed": false,
  "euclidean_W168_silhouette": 0.17255977601990258,
  "graph_component_count": 1,
  "graph_component_sizes": {
    "0": 156
  },
  "graph_is_connected": true,
  "warnings": [],
  "wall_seconds": 2.9006810998544097
}
```

새 Spectral seed42의 크기 multiset 일치 여부: `True`. 원본 Stage06E는 PCA 기반 번호, 기존 B2는 최소 업체 ID 기반 번호이므로 크기는 번호 순서가 아닌 multiset으로 비교합니다. 크기 일치만으로 업체별 분할 동일성을 입증하지 않습니다. 차이가 있으면 현재 결과와 기존 시도를 함께 검토해야 하며 기존 기록을 수정하지 않습니다.

## 9. Audit 범위와 예측 검증의 경계

검증 대상은 포인터·준비 metadata·W168·cohort·기준 K3 membership의 9개 파일 및 실행 소스입니다. 전체 원본/시간별 cache를 다시 검증한 audit가 아닙니다. 해당 파일을 원 bytes로 보관하고 실행 전후 SHA256을 비교합니다. 결과 ZIP에는 업체별 군집 label과 집계된 훈련 W168가 들어가며 원본 시간별 전력량·2020/2021 값 cache·예측 bank·checkpoint는 포함하지 않습니다.

이 단계에서 forecasting model fit, calibration, test prediction 및 예측오차 계산을 하지 않았습니다. 따라서 EWELD 예측 성능이 군집화 기법과 무관하다는 검증을 완료한 것이 아닙니다. 기존 B3의 2021 평가 이력도 그대로 유지하며, 이번 도구가 새 미관측 시험 구간을 만들었다고 주장하지 않습니다.

## 10. Master 결정 요청

1. 동일 K5의 업체 크기·편중, 공통 공간 분리도, seed 민감도, 실제 W168 패턴을 검토하십시오.
2. 다음 단계의 방법·K·대표 seed를 한 번 정하고 사용한 비교 결과 ZIP SHA256 및 입력 fingerprint를 기록하십시오.
3. 최소20 미충족 후보를 선택한다면 예외 승인 여부와 사유를 명시하십시오. 모든 후보가 부적합하면 기존 K3 유지 또는 별도 선언된 분할 절차를 선택할 수 있습니다.
4. 검토 완료 후 별도 실행 도구에서 새 partition을 활성화해야 합니다. `MASTER_DECISION_TEMPLATE.json`을 채워도 이 비교 도구는 자동 활성화하지 않습니다.

### 입력 식별자

```json
{
  "preparation_fingerprint": "e0e9e2a55704f776e54db75845049f665398f1228d54cb52e0797ace97f33929",
  "cohort_fingerprint": "9fe4f1dec54b61f6a8e1dbcd8aec754561b4cf2b24fae8252ad00a5837e0aea4",
  "partition_fingerprint": "6ed65f67cfbc79d0ee8390a20e1ffe3fa3816e077bc0433fce937af482f30d9c",
  "portable_preparation_fingerprint": "2620879bb86bcdc1e322eeaf243da6a06973bf15b3fca326457b9698fe64bd3b"
}
```

### 메트릭 정의 근거

- scikit-learn 1.7 ARI: https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.adjusted_rand_score.html
- scikit-learn 1.7 silhouette: https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.silhouette_score.html
- 원 논문 Supplementary Methods S3.2–S3.6 및 제공 원본 Stage06E 코드/설정.
