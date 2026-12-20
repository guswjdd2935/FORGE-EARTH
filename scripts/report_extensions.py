"""Export aggregate results for the four extension studies."""
from pathlib import Path
import json

ROOT=Path("artifacts/extensions")
OUT=Path("docs/results")
OUT.mkdir(parents=True,exist_ok=True)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def metrics(row):
    return {key:row[key] for key in ("f1","iou","precision","recall","false_positive_rate")}


summary={}
report=["# FORGE-EARTH 후속 연구","","## 1. 공개 모델 비교",
        "BIT_CD와 STANet의 공식 구현을 고정 커밋으로 가져와 같은 LEVIR-CD 원본 분할, 256픽셀 타일, ImageNet 초기화, AdamW, 30에포크로 학습한다.",
        "BIT는 BCE+Dice, STANet PAM은 원 논문의 변화 거리 기반 배치 균형 대조 손실을 무시 라벨에 맞게 적용한다. 기존 구현과 동일한 유효 영역 및 검증 임계값을 사용한다. 학습률과 손실 설정은 이 비교의 조건이다.",
        "공식 논문 성능 재현 여부는 별도로 판단한다. [BIT](https://github.com/justchenhao/BIT_CD/tree/adcd7aea6f234586ffffdd4e9959404f96271711) · [STANet](https://github.com/justchenhao/STANet/tree/6152d72f55df00a43d341580970be7a58c6b0cd5)",
        "", "| 모델 | 에포크 | Test F1 | IoU | 8px F1 |","|---|---:|---:|---:|---:|"]
previous=read(Path("artifacts/change-training/metrics.json"))
for name in ("unet-imagenet","unet-attention"):
    row=previous[name]
    report.append(f"| {name} | {row['epochs']} | {row['test']['0']['f1']:.4f} | {row['test']['0']['iou']:.4f} | {row['test']['8']['f1']:.4f} |")
summary["upstream"]={}
for name in ("bit","stanet"):
    row=read(ROOT/f"upstream/{name}.json")
    if row:
        summary["upstream"][name]={"epochs":row["epochs"],"best_epoch":row["best_epoch"],"parameters":row["parameters"],
                                   "validation":metrics(row["validation"]),"test":{k:metrics(v) for k,v in row["test"].items()}}
        report.append(f"| {name} | {row['epochs']} | {row['test']['0']['f1']:.4f} | {row['test']['0']['iou']:.4f} | {row['test']['8']['f1']:.4f} |")
    else:
        history=read(ROOT/f"upstream/{name}-history.json")
        report.append(f"| {name} | {len(history) if history else 0} | 대기 | 대기 | 대기 |")
        if history:
            summary["upstream"][name]={"history":history,"pending_test":True}
report+=["","## 2. 신뢰도 기반 정합 보정",
         "입력 두 영상의 수평·수직 기울기 유사도를 사용해 이동 후보를 계산한다. 검증 0/1/2/4/8픽셀 평균 F1을 최대화하고, 0픽셀 조건 F1 감소를 0.01 이하로 제한하는 게이트를 선택한다. 양 조건에서 좌우 16픽셀을 제외한다.",""]
alignment=read(ROOT/"alignment/metrics.json")
if alignment:
    summary["alignment"]=alignment
    report+=["| 픽셀 이동 | 무보정 F1 | 신뢰도 보정 F1 | 이동 추정 정확도 |","|---:|---:|---:|---:|"]
    for shift,row in alignment["test"].items():
        report.append(f"| {shift} | {row['baseline']['f1']:.4f} | {row['corrected']['f1']:.4f} | {row['corrected']['correct_shift_fraction']:.4f} |")
else:
    report.append("측정 결과 대기.")
report+=["","## 3. OSCD 다중분광 딥러닝",
         "이전 기준선과 같은 도시 분할 11/3/10개, 10m 정합 전 밴드를 사용한다. 각 도시를 128픽셀 타일로 구성하고 패딩은 무시한다. 학습 도시의 평균·표준편차로 정규화한다. 공유 CNN 인코더, 차이 특징 스킵, U-Net 디코더를 사용하며 RGB와 13밴드 입력을 동일 예산으로 학습한다.",
         "", "| 모델 | Test F1 | IoU |","|---|---:|---:|"]
old=read(Path("artifacts/final-study/oscd/metrics.json"))
for name,row in old["results"].items():
    report.append(f"| Logistic {name} | {row['test']['f1']:.4f} | {row['test']['iou']:.4f} |")
oscd=read(ROOT/"oscd/metrics.json")
if oscd:
    summary["oscd"]={k:v for k,v in oscd.items() if k!="results"}
    summary["oscd"]["results"]={}
    for name,row in oscd["results"].items():
        summary["oscd"]["results"][name]={"epochs":row["epochs"],"best_epoch":row["best_epoch"],"parameters":row["parameters"],
                                         "validation":metrics(row["validation"]),"test":metrics(row["test"])}
        report.append(f"| Siamese U-Net {name} | {row['test']['f1']:.4f} | {row['test']['iou']:.4f} |")
else:
    report.append("| Siamese U-Net RGB / 13 bands | 대기 | 대기 |")
report+=["","## 4. 마스크 인식 VLM",
         "기존과 동일한 Qwen3-VL 4B 초기 가중치와 LEVIR-CC 학습 1,024·검증 64·테스트 128 표본을 사용한다. LoRA r=8, 학습률 5e-5, 누적 8의 1에포크 학습 중 절반은 예측 변화 마스크가 추가된 세 이미지 입력을 사용한다. 나머지 절반은 두 이미지 입력으로 학습한다. 검증 ROUGE-L로 입력 모드를 고른다. 동일 홀드아웃에서 각 조건의 결과도 함께 기록한다.",
         "", "| 조건 | Token F1 | ROUGE-L |","|---|---:|---:|"]
for name,row in read(Path("artifacts/final-study/vlm/metrics.json"))["conditions"].items():
    report.append(f"| 기존 {name} | {row['token_f1']:.4f} | {row['rouge_l']:.4f} |")
vlm=read(ROOT/"vlm/metrics.json")
if vlm:
    summary["vlm"]={k:v for k,v in vlm.items() if k!="training_loss"}
    for name,row in vlm["test"].items():
        report.append(f"| Mask-aware {name} | {row['token_f1']:.4f} | {row['rouge_l']:.4f} |")
    report.append(f"검증에서 선택된 입력 방식은 {vlm['validation_selected_mode']}이다.")
else:
    report.append("| Mask-aware plain / mask | 대기 | 대기 |")
report+=["","## 실행 상태","","| 작업 | 상태 |","|---|---|"]
for name in ("bit","stanet","alignment","oscd","vlm"):
    marker=ROOT/name/"exit"
    status=("정상 종료" if marker.read_text().strip()=="0" else "오류 종료 "+marker.read_text().strip()) if marker.exists() else "실행 중 또는 대기"
    report.append(f"| {name} | {status} |")
report+=["","## 한계","정합 실험은 제어된 수평 이동을 사용한다. OSCD는 도시 규모가 작고 공식 지역 분할을 따른다. 캡션 비교는 이전 홀드아웃을 재사용하므로 완전히 새로운 외부 테스트셋에서의 일반화는 미검증이다. 자동 언어 지표 외의 사실성 검증에는 추가 정답이 필요하다.",
         "원본 데이터·가중치·공식 소스 복제본은 로컬에 저장하고 GitHub에는 집계값과 구현 연결 코드만 올린다."]
(OUT/"extensions.json").write_text(json.dumps(summary,indent=2)+"\n")
Path("docs/EXTENSIONS.md").write_text("\n".join(report)+"\n")
print("Extension report generated",flush=True)
