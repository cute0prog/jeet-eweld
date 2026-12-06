# EWELD K5 수치 Master 독립 검산

기준일: 2026-12-06. 판정: **PASS**, 검사 묶음 133개.

## 범위

제공된 CUSTOMER_SEED 29,376행의 오차합·제곱오차합·sMAPE합을 지표로 복원하고 CUSTOMER 9,792행의 세 seed 평균을 재집계했다. 전체64행, seed192행, cluster320행, K3–K5 고객9,792행/비교64행, target-bin960행과 seasonal16행의 산술을 직접 대조했다. 추가로 수용된 원K3 ZIP을 복원해 SHA256 `94bc9e05eec711ecba5ba460e2d9ab22f70df5fce40b463b3787e1a3594ab9fe`를 확인하고 정확한 production run의 고객9,792행/전체64행과 현재comparison의K3값·risk·key_target_digest를 직접 대조했다. 모두 일치했다. 원 NPZ·checkpoint를 다시 열지 않았고 월별검토는 별도 Master 담당 범위다.

## 주요 결과

- FT/L2 16계열 모두 Hierarchical MAE<Global이고 Hierarchical MAE>Fixed다.
- Hierarchical의 Fixed 대비 악화 고객 수는 14계열에서 감소하고 2계열에서 동일하다.
- K3→K5에서 Raw/Fixed FT 및 L2의 MAE는 각각8모델 모두 감소한다. Hierarchical은 FT3개 개선/5개 악화, L2 2개 개선/6개 악화다.
- L2의 FT 대비 MAE 우세 모델 수는 Raw 5/8, Fixed 4/8, Hierarchical 2/8이다.
- L2 Hierarchical은 Scratch보다6/8모델의 MAE가 낮고 DLinear·PatchTST에서는 높다.
- **L2 Hierarchical의 연간3seed평균 severe=0은8모델에만 해당한다.** FT Hierarchical은 NLinear2고객 및 iTransformer1고객의 severe가 남는다. 따라서16계열 전체 severe0이라고 쓰면 안 된다.
- L2 Hierarchical의 개별seed severe는6행이며 iTransformer seed42·123에 각3고객이 남는다. 전체고객3seed평균0과 개별seed0은 다르다.
- TSMixer Hierarchical L2는 실제학습을 모두 완료한 후 λ=0인112고객이 Global과 같다. λ>0인 c1의41고객은35개 개선/6개 악화, 악화율14.634146%다. 이는 VEA 구조적fallback과 다른 경우다.
- 현재K5 neural64출력의sMAPE는 모두naive24보다 높다. Fixed16의0구간기여 차이는전체sMAPE격차의 88.5250–96.4815%다.

## 추가 실험 판단에 주는 의미

수치 불일치나 미완료 때문에 K5 재학습/Resume를 요구할 근거는 발견하지 않았다. K5의 raw/fixed 개선과hierarchical 혼재는 공개자료에서 관찰된 분할 민감도 및 정확도·위험 절충으로 보고할 수 있다. 월별 지원·잔여손해를 보충하려면 새모델보다 PC에 존재하는 월별기록의 소형요약을 회수하는 무학습 후속이 직접적이다. 현재자료만으로 모든월에서 severe가 없다고 주장할 수 없다.

## 부속 파일

- K5_NUMERIC_MASTER_REVIEW.json: 전체 검사 및 수치 사실
- K5_MASTER_TRADEOFFS16.csv:16계열 정확도·위험 비교
- K5_MASTER_K3_K5_DIRECTIONS.csv:K3/K5 방향 수
- K5_MASTER_HIER_SEVERE_CUSTOMERS.csv:연간3seed평균 severe 잔여고객
- K5_MASTER_HIER_SEED_SEVERE.csv:개별seed severe
- K5_MASTER_ZERO_GAP64.csv:현재K5 ZERO기여 분해

새 학습·예측·보정·p-value·CI를 생성하지 않았다.
