# FORGE-EARTH

시계열 위성영상의 자기지도 표현 학습과 멀티모달 이상·변화 탐지 연구. 첫 실행은 LEVIR-CD에서 픽셀 차이, 공유 CNN, 공간 토큰 기반 양방향 시점 어텐션을 비교한다.

상태는 scripts/status_change_detection.sh로 확인한다. 중단 후 nohup scripts/run_change_detection.sh를 다시 실행하면 파일 다운로드와 학습을 재개한다. 로그, PID, GPU 샘플, 체크포인트와 실험 결과는 artifacts/change-detection/에 있다. 학습은 콘다 khj 환경과 기존 FORGE의 공유 GPU 잠금을 사용한다.

[연구 프로토콜](docs/RESEARCH_PROTOCOL.md) · [데이터셋](docs/DATASET_ANALYSIS.md) · [논문 초안](papers/CHANGE_DETECTION.md)

[전체 분할 학습 및 자기지도 비교](docs/TRAINING.md)는 본학습 설정, 파일럿 오탐 분석과 VLM 준비 상태를 정리한다. 실행 상태는 scripts/status_training.sh에서 확인한다.

## 추가 연구 및 결과 공개

[연구 결과](docs/RESULTS.md)와 [집계 JSON](docs/results/summary.json)에서 전체 LEVIR-CD 실험과 추가 비교를 확인할 수 있다.

- scripts/fetch_oscd.py 및 scripts/evaluate_oscd.py: OSCD 공식 지역 분할 기반 10 m RGB / 13밴드 기준선.
- scripts/final_vision.py: 밝기, 노이즈, blur, 해상도 저하 강건성, 정상 셀 기반 이상 점수, 독립 시드 추가 비교.
- scripts/final_vlm.py: LEVIR-CC 4B LoRA 및 예측 마스크를 사용한 네 조건의 캡션 평가.
- scripts/run_final_vlm.sh, scripts/run_final_vision.sh: 기존 khj 환경과 GPU 잠금을 사용하는 독립 실행 및 체크포인트 재개.
- scripts/status_final.sh: 실제 상태 및 로그 확인.
- scripts/report_final.py: 확보된 집계 지표를 보고서로 내보낸다.

원본 데이터는 공급자 이용 조건을 따르며 저장소에 포함하지 않는다. 실행별 체크포인트와 로그는 artifacts/final-study에 보관된다.

### 통합 추론

정합된 두 RGB 영상에서 변화 마스크, 후보 영역 좌표, 변화 면적 비율 및 Qwen3-VL 설명을 생성한다. 본학습 어댑터 경로를 제공하면 학습 모델을 사용한다.

```bash
conda activate khj
export PYTHONPATH=artifacts/vlm-prep/vendor
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
python -m scripts.infer_change t1.png t2.png --output artifacts/demo --adapter artifacts/final-study/vlm/adapter
```

## 후속 모델 비교와 개선

[후속 연구](docs/EXTENSIONS.md) · [집계 JSON](docs/results/extensions.json)

- 공식 BIT와 STANet PAM 고정 리비전 연결 및 동일 분할 재학습.
- 검증 기반 신뢰도 게이트를 적용한 수평 정합 보정.
- OSCD 도시 단위 RGB·13밴드 Siamese U-Net 비교.
- 동일 LEVIR-CC 학습 예산의 예측 마스크 인식 LoRA.

공식 소스는 scripts/fetch_upstream.sh로 확보한다. BIT의 추가 의존성은 다음 명령으로 프로젝트 안에 설치할 수 있다.

```bash
conda activate khj
python -m pip install --no-deps --target artifacts/extensions/vendor/python einops==0.8.2
scripts/status_extensions.sh
```

각 실험은 nohup scripts/run_extension.sh bit 또는 stanet, alignment, oscd, vlm 인자로 재개한다. 공유 GPU 잠금과 실험별 체크포인트를 사용한다. scripts/publish_extensions.sh는 모든 작업 종료 후 집계 결과를 GitHub에 반영한다.
