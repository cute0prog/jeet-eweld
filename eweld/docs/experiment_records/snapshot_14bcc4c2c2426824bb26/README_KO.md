# EWELD 중요 실험 결과 보존

이 폴더는 완료 상태와 파일 해시를 확인한 결과 스냅샷입니다. 새 학습·예측·과학적 평가를 수행하지 않았습니다.

**포함 범위:** K3, K5, NOFIT_SIZE1, SMAPE_DIAGNOSTIC, CLUSTER_COMPARE, PREPARATION

원 경로·완료 상태·fingerprint·파일 SHA와 압축 대응표는 INDEX.json에 있습니다. MANIFEST.json은 이 폴더의 모든 보존 파일을 검증합니다. SOURCE_FILES.json은 같은 커밋에 저장하는 현재 소스코드의 파일 해시를 기록합니다.

큰 CSV/JSON은 원 바이트를 손실 없이 gzip 압축했습니다. 여러 .partNNNN.gz가 있으면 각 파일을 숫자 순서대로 해제한 바이트를 연결한 뒤 .parts.json의 원 SHA256을 확인하십시오. CSV 행을 일부 제거하지 않았습니다.

이 스냅샷에는 raw 데이터·전체 점별 예측 배열·모델 checkpoint·가상환경·인증/콘솔 로그가 없습니다. 실험을 다른 PC에서 재개하려면 별도 PackTransfer 또는 전체 작업 백업을 사용합니다.

K3는 주 외부 결과, K5는 사후 민감도, size1은 이미 관찰한 TEST에서 저장 예측을 고정한 단일 구성요소 절제라는 기존 해석을 유지합니다.
