# 변화 탐지 논문 검토 초안

| 논문 | 아이디어와 구현 상태 |
|---|---|
| [STANet](https://github.com/justchenhao/STANet) | 공유 시각 인코더와 시공간 어텐션으로 영상 간 특징 거리를 학습한다. 파일럿은 공유 인코더와 절댓값 차이를 기준으로 사용한다. |
| [BIT](https://arxiv.org/abs/2103.00208) | 의미 토큰으로 시공간 문맥을 모델링하고 픽셀 특징으로 되돌린다. 파일럿은 공간 토큰에 직접 교차 어텐션을 적용하는 독립 구현이다. |
| [Seasonal Contrast](https://openaccess.thecvf.com/content/ICCV2021/html/Manas_Seasonal_Contrast_Unsupervised_Pre-Training_From_Uncurated_Remote_Sensing_Data_ICCV_2021_paper.html) | 재방문 영상을 활용해 계절 변화에 대한 표현을 학습한다. 이 프로젝트의 첫 자기지도 비교는 같은 시점의 독립 증강으로 양성 쌍을 만들 계획이다. |
| [RSICCformer](https://github.com/Chen-Yang-Liu/RSICC) | 2시점 특징을 비교하고 변화 설명을 생성한다. LEVIR-CC와 예측 마스크를 쓰는 VLM 평가의 후속 참조다. |
| [SIA 원격탐사 VLM 논문](https://doi.org/10.5194/isprs-archives-XLVIII-G-2025-249-2025) | 공식 논문 링크를 조사 대상으로 기록했다. 데이터 생성·학습 방법의 상세 비교는 미완료다. |
| [AnyTime-CD](https://doi.org/10.1016/j.rse.2026.115239) | 공개 초록과 프리뷰에서 불규칙 시계열, 공간 오정합, 라벨 부족을 다루는 자기지도 연구임을 확인했다. 전문과 공식 코드는 확보하지 않았다. |
