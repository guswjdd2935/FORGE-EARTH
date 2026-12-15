# FORGE-EARTH

시계열 위성영상의 자기지도 표현 학습과 멀티모달 이상·변화 탐지 연구. 첫 실행은 LEVIR-CD에서 픽셀 차이, 공유 CNN, 공간 토큰 기반 양방향 시점 어텐션을 비교한다.

상태는 scripts/status_change_detection.sh로 확인한다. 중단 후 nohup scripts/run_change_detection.sh를 다시 실행하면 파일 다운로드와 학습을 재개한다. 로그, PID, GPU 샘플, 체크포인트와 실험 결과는 artifacts/change-detection/에 있다. 학습은 콘다 khj 환경과 기존 FORGE의 공유 GPU 잠금을 사용한다.

[연구 프로토콜](docs/RESEARCH_PROTOCOL.md) · [데이터셋](docs/DATASET_ANALYSIS.md) · [논문 초안](papers/CHANGE_DETECTION.md)

[전체 분할 학습 및 자기지도 비교](docs/TRAINING.md)는 본학습 설정, 파일럿 오탐 분석과 VLM 준비 상태를 정리한다. 실행 상태는 scripts/status_training.sh에서 확인한다.
