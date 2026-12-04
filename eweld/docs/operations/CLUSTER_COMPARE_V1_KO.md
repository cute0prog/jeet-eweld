# EWELD 세 클러스터링 기법 비교 V1 — 먼저 읽으십시오

이 패키지는 현재 PC의 검증된 EWELD 준비 캐시에서 **156개 업체의 W168**를 읽어,
최종 논문의 세 군집화 기법으로 K5 분류를 실행하고 Master 검토 ZIP을 만듭니다.
배포 ZIP 자체에 EWELD 실자료 계산 결과가 들어 있는 것은 아닙니다.

## 1. 이번 실행의 조건

| 항목 | 고정 값 |
|---|---|
| 작업 폴더 | D:\jeet_eweld |
| Python | D:\jeet_eweld\eweld\.venv_paper310\Scripts\python.exe |
| 업체 | 기존 pretest cohort 156개, 동일 ID/순서 |
| 클러스터링 값 | 2018–2019년 W168 mean-ratio, 월00시~일23시 |
| 기존 참조 | Spectral K3: 66 / 48 / 42 |
| 새 후보 | Spectral NN20 / 행별 z KMeans / correlation K-medoids, 각 직접 K5 |
| 대표 분류 | 세 방법 모두 seed42 고정 |
| 추가 진단 | seeds123·777; 총 3방법×3seed=9회 군집 적합 |
| 최소 업체 기준 | 20 유지; 18~19는 경계 사례이며 예외 미승인 |
| 다음 단계 | Master 기법·K 선택 대기 |

원본 소스는 초기 큰 군집 하위 분할 코드와 최종 Stage06E 코드가 함께 들어 있습니다.
이번 실행은 최종 원고의 세 방법을 기준으로 하며 초기 K3 경계를 보존한 재분할을 뜻하지 않습니다.
원본 최종 Stage06E의 5seed 중 평균 ARI 최대 대표선정과도 구별합니다.
이번에는 현재 EWELD seed42와 연결하기 위해 대표42를 사전 고정했습니다.

## 2. 실행 — PowerShell 두 줄

다운로드 ZIP을 D:\tmp에 풀어 아래 파일이 보이게 하십시오.

`D:\tmp\JEET_EWELD_CLUSTER_COMPARE_V1\00_INSTALL_AND_RUN.ps1`

기존 EWELD preparation/transfer 작업이 종료된 PowerShell에서 실행하십시오.

```powershell
Set-Location 'D:\tmp\JEET_EWELD_CLUSTER_COMPARE_V1'
.\00_INSTALL_AND_RUN.ps1
```

관리자 PowerShell이나 Python 명령 입력이 필요 없습니다. 기존 EWELD 전용 Python을 사용하며
네트워크 다운로드/패키지 설치를 하지 않습니다. Windows PowerShell parser로 두 실행 파일을
먼저 검사하고 package SHA256, 기존 저장소/환경 소유권을 확인합니다.

설치기는 새 도구 파일만 추가합니다. 기존 준비/학습 코드와 Git 설정을 덮어쓰지 않습니다.
이미 같은 파일이 있으면 재사용하며 다른 내용의 파일이 있는 경우 이를 보존하고 보고합니다.
설치 중과 계산 중에는 기존 EWELD WORK.lock을 공유하고, 둘 사이에 설치 잠금을 해제합니다.
GPU는 사용하지 않고 해당 프로세스의 CPU/BLAS thread 수를 1로 제한합니다.

설치 후 재실행할 때에는 다음 두 줄을 사용할 수 있습니다.

```powershell
Set-Location 'D:\jeet_eweld'
.\eweld\scripts\14_CLUSTER_COMPARE.ps1
```

매 실행은 새 결과 폴더를 만듭니다. 이전 결과를 지우지 않습니다.

## 3. 정상 완료와 결과 위치

콘솔의 정상 마지막 상태:

```text
status=COMPARISON_COMPLETE_PENDING_MASTER_REVIEW
AUDIT / audit=PASS
RETURN ZIP: D:\jeet_eweld\eweld\results\returns\JEET_EWELD_CLUSTER_COMPARE_RESULT_<실행ID>.zip
EWELD clustering review final exit code: 0
```

결과 폴더:

`D:\jeet_eweld\eweld\results\clustering_compare\<실행ID>\`

반환 ZIP:

`D:\jeet_eweld\eweld\results\returns\JEET_EWELD_CLUSTER_COMPARE_RESULT_<실행ID>.zip`

설치 evidence ZIP은 D:\tmp\EWELD_CLUSTER_COMPARE_INSTALL_REPORTS에 별도로 남습니다.
Master에 보낼 파일은 **CLUSTER_COMPARE_RESULT ZIP**입니다.

## 4. Master가 볼 파일

| 파일 | 내용 |
|---|---|
| MASTER_REVIEW_KO.md / REPORT.html | 전체 비교표, 기준 판단, 그림, 해석 한계 |
| PROMPT_TO_MASTER_KO.txt | 메인 채팅에 전달할 검토 요청문 |
| tables/customer_memberships_seed42.csv | 업체마다 현재 K3와 세 K5 분류를 나란히 표시 |
| tables/primary_summary.csv | 대표 seed42 군집 크기, 최소20 여부, 편중, silhouette |
| tables/memberships_all_seeds.csv | 모든 9회 분류의 업체별 label |
| tables/seed_stability.csv / seed_pairwise_ari.csv | 초기 seed에 따른 분류 안정성 |
| tables/primary_pairwise_comparison.csv / pairwise_crosstabs.csv | 방법 간 ARI/NMI 및 업체 겹침 |
| figures/primary_cluster_sizes.png | 군집별 업체 수와 20명 기준선 |
| figures/w168_cluster_mean_profiles.png | 동일 원 W168 공간의 주간 평균 패턴 |
| diagnostics/geometry.json | 연결 그래프, 평탄 profile, 비유한 correlation distance |
| AUDIT.json / EVIDENCE_MANIFEST.json | 입력·소스 전후 검사 및 반환 파일 SHA256 |
| MASTER_DECISION_TEMPLATE.json | 아직 선택하지 않은 Master 기록 양식 |

C0 같은 번호는 기법 안에서만 의미가 있습니다. 서로 다른 기법의 C0가 같은 업체군은 아닙니다.
같은 K5의 ARI/NMI와 실제 업체 목록으로 비교하십시오.

## 5. 보존 범위와 audit

기존 CURRENT_PREPARATION.json, W168.csv, cohort, K3 membership/partition은 그대로 둡니다.
준비 pointer + 허용 metadata/W168/cohort/partition 총9파일만 읽고 원 bytes로 해시를 확인합니다.
전체 원본/시간별 cache를 재검증했다는 뜻은 아닙니다.

반환 ZIP에 훈련 W168 집계값과 업체 membership을 포함하므로 다음 검토에서 직접 재확인할 수 있습니다.
원본 CSV/ZIP, 시간별 전력량 cache, 모델 checkpoint, selection/test 예측 bank는 읽지 않습니다.
기존 metadata에 개발구간 presence와 시험구간 품질 건수가 있는 사실은 숨기지 않습니다.
업체 선정은 기존 pretest 조건이며 이번 군집화 특징만 2018–2019년 값입니다.

무결성 audit PASS와 minimum20 충족은 별개입니다. 예를 들어 최소18을 얻어도 보고서는 정상 작성하되
그 후보는 `minimum_size_passed=false`, `minimum_size_exception_status=NOT_APPROVED`로 남습니다.
업체를 빼거나 다른 군집으로 옮겨 합격시키지 않습니다.

원본 K-medoids가 사용하는 correlation distance의 비유한 값 처리(nan→0, +inf→2, -inf→0)는 유지하고
해당 업체와 건수를 노출합니다. 정의되지 않는 silhouette는 N/A와 사유로 남깁니다.

후보 선정, CURRENT_PREPARATION 변경, forecasting model 학습, calibration, test prediction,
예측오차 계산은 이 도구의 동작에 포함되지 않습니다. 분류 결과만으로 예측 성능의 기법 강건성을
검증했다고 표현하지 마십시오. 기존 B3의 2021 평가 이력은 별도 기록으로 유지해야 합니다.

## 6. 실패 시

실패 코드가 나오면 마지막에 표시한 결과 ZIP을 올려주십시오.
Python 시작 전에 실패한 경우 설치 evidence ZIP 및 launcher summary에 원인이 남습니다.
환경 버전이나 준비 fingerprint가 달라지면 자동 재준비하지 않고 보고합니다.
현재 V1을 임의로 수정하여 최소20을 낮추거나 다른 준비 캐시에 적용하지 마십시오.
파일 점검 프로그램의 일시적 접근 거부는 제한된 재시도로 처리하고, 지속되면 원본을 보존한 채 중단합니다.

이번 패키지는 Linux의 합성 자료에서 검증합니다. Windows native parser는 사용자 PC 실행 시 검사하며,
실제 EWELD 156개 업체의 군집 분포와 Windows 실행 성공은 반환 결과로 확인해야 합니다.
자세한 배포 검증 결과는 VALIDATION_REPORT.json / VALIDATION_REPORT_KO.md를 보십시오.

## 7. 소스 저장 및 다른 PC로 이동

이번 코드는 기존 Git Save 허용 경로인 eweld/code·scripts·configs·docs·tests 아래에 추가됩니다.
결과는 기존 ignore 경로인 eweld/results 아래에 저장됩니다. GitHub에는 코드를,
결과/데이터는 기존 transfer 절차나 파일 복사로 별도 이동하는 구조를 유지합니다.

실행을 확인한 뒤 기존의 로컬 저장 명령을 사용하십시오.

```powershell
Set-Location 'D:\jeet_eweld'
.\tools\JEET.ps1 -Action Save -Message 'Add EWELD three-method K5 clustering review V1'
```

이 도구는 Save/Push를 자동으로 실행하지 않습니다. GitHub 전송은 기존 Push 절차의 별도 작업입니다.
현재 확인된 기존 로컬 commit은 741a05a3402508ce8126ef7fe3f58b1a04c225c6이며 제공된 evidence는
원격 Push 완료를 증명하지 않습니다.
