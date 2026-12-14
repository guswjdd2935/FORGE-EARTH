# 변화 탐지 데이터

| 데이터 | 접근과 조건 |
|---|---|
| [LEVIR-CD 원본](https://justchenhao.github.io/LEVIR/) | Google Earth 정책 준수 및 학술 용도 제한. 1024×1024 RGB 2시점과 이진 변화 마스크. [미러](https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/tree/6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6)의 분할 ZIP 체크섬을 고정해 받는다. 검증 ZIP 64쌍과 실제 RGB·마스크 디코딩을 확인했다. |
| [OSCD](https://rcdaudt.github.io/oscd/) | 공식 소개와 배포 링크 확인. 실제 다운로드·밴드 분석과 이용 조건 확인은 후속 작업이다. |
| [LEVIR-CC 저자 코드](https://github.com/Chen-Yang-Liu/RSICC) | [배포 카드](https://huggingface.co/datasets/lcybuaa/LEVIR-CC)의 Apache-2.0 표기와 원본 영상 이용 조건을 별도로 확인해야 한다. LEVIR-CD와 영상·지역 중복 여부는 미검증이다. |

이전 Alignment 폴더를 기존 경로와 접근 가능한 작업 공간에서 찾지 못했다. 이번 파일럿은 이전 실험 없이 독립적으로 시작했다.

미러의 학습 표본 3개에서 공식 이진값 외 회색 마스크 값 156을 13픽셀 발견했다. 해당 값은 학습 손실과 평가 혼동 행렬에서 제외한다. 다른 예외 값이 나타나면 실행을 중지한다.
