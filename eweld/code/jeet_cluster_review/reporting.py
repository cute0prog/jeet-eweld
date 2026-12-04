"""Human review documents. All decisions remain blank until Master review."""
from __future__ import annotations

import html
import json
from pathlib import Path

from jeet_portable.common import atomic_bytes, atomic_json


def _fmt(value, digits=4):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers, rows):
    def cell(value):
        return _fmt(value).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]])


def write_master_report(outdir: Path, report: dict, audit: dict):
    comparison = report.get("comparison", {})
    rows = comparison.get("primary_rows", [])
    table_rows = []
    for row in rows:
        sizes = row.get("cluster_sizes", {})
        table_rows.append([
            row["method"], " / ".join(str(sizes.get(str(i), "?")) for i in range(5)),
            row.get("minimum_cluster_size"), row.get("maximum_cluster_size"),
            f"{100 * row['maximum_cluster_fraction']:.1f}%" if "maximum_cluster_fraction" in row else "N/A",
            "충족" if row.get("minimum_size_passed") else "미충족 · 예외 미승인",
            row.get("common_w168_euclidean_silhouette"),
        ])
    summary_table = _table(["기법 / seed42", "C0 / C1 / C2 / C3 / C4", "최소", "최대", "최대 비중", "모두 20 이상", "공통 W168 silhouette"], table_rows)
    stability = comparison.get("stability_rows", [])
    stability_table = _table(["기법", "완료 seed 수", "seed 쌍", "평균 ARI", "최소 ARI"], [
        [r["method"], r["complete_k5_seeds"], r["pair_count"], r["mean_seed_ari"], r["minimum_seed_ari"]] for r in stability])
    pair_rows = comparison.get("pairwise_rows", [])
    pairs_table = _table(["partition A", "partition B", "ARI", "NMI"], [
        [r["partition_a"], r["partition_b"], r["ari"], r["nmi"]] for r in pair_rows])
    aligned_table = _table(["기법", "방법별 공간/거리", "방법별 silhouette", "정의 불가 사유"], [
        [r["method"], r.get("method_aligned_metric"), r.get("method_aligned_silhouette"),
         r.get("method_aligned_silhouette_error") or "없음"] for r in rows])
    fingerprints = report.get("input_fingerprints", {})
    geometry = comparison.get("geometry_diagnostics", {})
    graph = geometry.get("spectral_graph", {})
    baseline = report.get("current_baseline", {})
    previous = comparison.get("previous_k5_attempt")
    previous_text = json.dumps(previous, ensure_ascii=False, indent=2) if previous is not None else "기존 K5 시도 정보 없음"
    failed = report.get("status") != "COMPARISON_COMPLETE_PENDING_MASTER_REVIEW"
    opening = ("**실행이 완료되지 않았습니다. 이 자료로 최종 기법을 선택하지 마십시오.**\n\n" + report.get("error", "오류 상세는 AUDIT.json과 ERROR_TRACEBACK.txt를 확인하십시오.")) if failed else (
        "**세 기법의 K5 업체별 분류를 완료했습니다. 최종 기법·K 선택과 최소 업체 기준의 예외 승인은 아직 하지 않았습니다.**")
    text = f"""# EWELD 세 클러스터링 기법 비교 — Master 검토용

{opening}

- 실행 상태: `{report.get('status')}`
- 무결성 audit: `{audit.get('status')}`
- 다음 단계: `MAIN_SELECTION_PENDING`
- 생성 시각(UTC): {report.get('finished_utc', report.get('started_utc'))}

## 1. 동일 조건과 현재 기준

고정된 pretest 업체 {baseline.get('n', 'N/A')}개를 동일 순서로 사용했습니다. 업체 선정은 기존 준비 절차의 훈련/개발 구간 presence 기준을 이미 적용한 결과이며, 이번 군집화에 들어가는 전력 특징은 2018-01-01 이상 2020-01-01 미만의 W168입니다. 업체 선정까지 훈련 구간만 사용했다는 뜻은 아닙니다.

현재 활성 partition은 K3, 업체 수 `{baseline.get('cluster_sizes', {})}`입니다. 이 자료는 새 비교 결과이며 현재 K3 partition이나 CURRENT_PREPARATION 포인터를 갱신하지 않습니다. 기존 파일 전후 확인은 AUDIT.json을 보십시오.

## 2. 대표 seed42의 K5 비교

{summary_table}

각 행의 C0~C4는 해당 방법 안의 번호입니다. 다른 방법의 같은 번호가 같은 업체 집합이라는 뜻은 아닙니다. 업체별 대조는 `tables/customer_memberships_seed42.csv`를 사용하십시오.

**최소20 기준은 변경하지 않았습니다.** 18~19는 경계 사례로 표시할 뿐 합격이 아닙니다. 모든 업체를 유지했고, 균형을 맞추기 위한 업체 이동·제외·군집 합치기·좋은 seed 재선택은 하지 않았습니다. 최소20을 충족하지 못한 후보를 채택하려면 Master가 사유와 예외를 별도로 기록해야 합니다. Audit PASS는 실행과 무결성 확인을 뜻하며 최소20 미충족 후보의 승인으로 해석하면 안 됩니다.

![군집 크기 비교](figures/primary_cluster_sizes.png)

## 3. 원본 알고리즘과 이번 비교의 차이

최종 논문의 세 기법인 `spectral_nn_k05`, `z_kmeans_k05`, `kmedoids_correlation_k05`의 원본 Stage06E `fit_method`를 수정 없이 호출합니다. Spectral은 mean-ratio W168에 NN20/n_init20을 사용하고, z K-means만 업체 행별 z 변환 후 n_init50/max_iter1000을 사용합니다. Correlation K-medoids는 원 소스의 자체 구현(n_init5/max_iter100)입니다.

초기 소스의 큰 군집 재분할 절차도 확인했습니다. 그러나 최종 원고의 세 기법은 모두 직접 K5 적합이며, 이번 결과를 K3 군집의 경계를 보존한 하위 분할 결과라고 부르지 않습니다. 초기 코드의 KShape 대안 역시 이번 실행 대상이 아닙니다. 상세 계보는 제공 도구의 CLUSTER_COMPARE_V1_SOURCE_REVIEW_KO.md에 있습니다.

이번 대표 결과는 seed42로 사전 고정하고 123·777을 안정성 진단으로 계산했습니다. 원 Stage06E의 5 seeds(42·123·777·2024·2025) 및 평균 pairwise ARI 최대 대표선정 절차와 다릅니다. 따라서 원 알고리즘을 외부 자료에 적용한 비교이며 원래 1,289개 업체/2023년 전체 실험 프로토콜의 완전 재현은 아닙니다. 80% subsampling 안정성은 이번에 실행하지 않았습니다.

## 4. Seed 안정성

{stability_table}

ARI는 군집 번호를 바꿔도 같은 업체 분할이면 같은 값을 줍니다. 1은 동일 분할이며 무작위 분할의 기대값은 0 부근입니다. 모든 쌍은 `tables/seed_pairwise_ari.csv`에 있습니다. seed 안정성만으로 표본 교란 안정성이나 예측 성능 강건성을 증명하지 않습니다.

## 5. 방법 간 업체 배치 차이

{pairs_table}

첫 세 K3 대조는 현재 기준과의 차이를 설명합니다. K5 방법 간 세 쌍은 같은 K에서 분류법 차이를 보여줍니다. NMI는 우연 일치를 보정하지 않은 지표이며 ARI와 함께 해석합니다. 세부 교차표는 `tables/pairwise_crosstabs.csv`입니다. 높은 일치도도 미래 예측 성능의 동일성을 보장하지 않습니다.

## 6. 공통 공간과 방법별 분리도

{aligned_table}

2절의 공통 silhouette는 모든 방법에 원 mean-ratio W168와 Euclidean 거리를 사용했습니다. 위 방법별 점수는 다른 공간/거리를 사용하므로 숫자만 나열해 최고 기법을 자동 선정하지 않습니다. 분리도·규모 균형·안정성·전력 패턴의 해석 가능성을 함께 검토하십시오.

![원 W168 군집 평균](figures/w168_cluster_mean_profiles.png)

## 7. 기하학 및 원본 동작 진단

- flat/near-flat profile 수(std < 1e-12): {geometry.get('flat_or_near_flat_row_count', 'N/A')}
- 해당 업체: {geometry.get('flat_or_near_flat_customer_ids', [])}
- correlation distance 비유한 항목 수: {geometry.get('correlation_distance_nonfinite_entries', 'N/A')}
- Spectral NN20 연결 성분 수: {graph.get('component_count', 'N/A')}
- 연결 성분별 업체 수: {graph.get('component_sizes', [])}

원본 K-medoids는 비유한 correlation distance를 nan→0, +inf→2, -inf→0으로 바꿉니다. 이번에도 그 동작을 유지하고 영향받는 업체·거리 수를 공개합니다. 이 경우 해당 기법의 해석상 제한을 Master가 검토해야 합니다. 정의되지 않는 silhouette를 유리한 숫자로 바꾸지 않습니다. 상세는 `diagnostics/geometry.json`입니다.

## 8. 기존 K5 시도와 재계산 대조

기존 준비 과정은 선택된 K3의 업체별 label만 저장했습니다. K5는 아래 시도 통계가 있는 경우 이를 비교합니다.

```json
{previous_text}
```

새 Spectral seed42의 크기 multiset 일치 여부: `{comparison.get('spectral_seed42_size_multiset_matches_previous_attempt')}`. 원본 Stage06E는 PCA 기반 번호, 기존 B2는 최소 업체 ID 기반 번호이므로 크기는 번호 순서가 아닌 multiset으로 비교합니다. 크기 일치만으로 업체별 분할 동일성을 입증하지 않습니다. 차이가 있으면 현재 결과와 기존 시도를 함께 검토해야 하며 기존 기록을 수정하지 않습니다.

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
{json.dumps(fingerprints, ensure_ascii=False, indent=2)}
```

### 메트릭 정의 근거

- scikit-learn 1.7 ARI: https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.adjusted_rand_score.html
- scikit-learn 1.7 silhouette: https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.silhouette_score.html
- 원 논문 Supplementary Methods S3.2–S3.6 및 제공 원본 Stage06E 코드/설정.
"""
    atomic_bytes(outdir / "MASTER_REVIEW_KO.md", text.encode("utf-8"))
    decision = {"schema": "JEET_EWELD_CLUSTERING_MASTER_DECISION_TEMPLATE_V1",
                "status": "NOT_DECIDED", "comparison_run_id": outdir.name,
                "source_result_zip_sha256": None, "selected_method": None, "selected_k": None,
                "representative_seed": None, "minimum_required_customers": 20,
                "minimum_size_exception_approved": None, "reason": None, "reviewer": None,
                "reviewed_at": None, "input_fingerprints": fingerprints,
                "activates_partition_when_edited": False}
    atomic_json(outdir / "MASTER_DECISION_TEMPLATE.json", decision)
    handoff = f"""Master 검토 요청: EWELD 세 기법 K5 grouping 비교

00) MASTER_REVIEW_KO.md(또는 REPORT.html), AUDIT.json, RESULT.json을 먼저 확인하십시오.
01) 상태={report.get('status')}; audit={audit.get('status')}; 최종 선택 미실시.
02) 동일 pretest 156개 업체의 2018–2019 W168. 현재 K3=66/48/42는 보존합니다.
03) 원본 최종 세 기법: Spectral NN20, row-z KMeans, correlation K-medoids. 모두 직접 K5.
04) 대표 seed42 고정, seeds123/777 진단. 원본5seed ARI 대표선정과 다른 외부자료용 비교 조건입니다.
05) minimum20을 만족하는지 검토하고, 미충족(예:18) 채택은 명시적 예외 여부/사유를 남겨주십시오.
06) tables/customer_memberships_seed42.csv에 업체별 네 partition(K3+K5세기법)이 있습니다.
07) 구조 비교이므로 forecasting 성능의 clustering 강건성 검증으로 해석하지 마십시오.
08) 방법/K/seed와 허용 기준을 결정해 다음 실행 지시서로 보내주십시오. 자동 활성화/학습을 수행하지 않았습니다.
"""
    atomic_bytes(outdir / "PROMPT_TO_MASTER_KO.txt", handoff.encode("utf-8-sig"))
    # Self-contained readable HTML uses escaped report text and local figures;
    # it needs no network, JavaScript, document renderer, or additional package.
    page = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>EWELD 클러스터링 비교 — Master 검토</title>
<style>body{{font-family:system-ui,'Malgun Gothic',sans-serif;max-width:1180px;margin:32px auto;padding:0 24px;color:#183449;background:#f6f8fa}}h1{{font-size:27px}}.status{{background:#e7f0f6;padding:16px;border-left:5px solid #307c9c}}img{{width:100%;background:white;margin:18px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.75 system-ui,'Malgun Gothic',sans-serif;background:white;padding:24px;border:1px solid #dbe3e8}}a{{color:#145c84}}</style>
<h1>EWELD 세 기법 K5 클러스터링 비교</h1><div class="status">{html.escape(report.get('status', 'UNKNOWN'))} · Audit {html.escape(audit.get('status', 'INCOMPLETE'))} · Master 선택 대기</div>
<p><a href="tables/customer_memberships_seed42.csv">업체별 분류표</a> · <a href="tables/primary_summary.csv">군집 요약 CSV</a> · <a href="MASTER_REVIEW_KO.md">전체 검토 문서</a> · <a href="AUDIT.json">Audit</a></p>
<img src="figures/primary_cluster_sizes.png" alt="K5 군집별 업체 수"><img src="figures/w168_cluster_mean_profiles.png" alt="원 W168 군집 평균">
<pre>{html.escape(text)}</pre></html>"""
    atomic_bytes(outdir / "REPORT.html", page.encode("utf-8"))
