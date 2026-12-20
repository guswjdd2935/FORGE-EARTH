"""Export compact measured results and a readable report for version control."""
import json
from pathlib import Path
import statistics
from caption_metrics import caption_metrics

ROOT=Path("artifacts/final-study")
OUT=Path("docs/results")
OUT.mkdir(parents=True,exist_ok=True)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def metrics(row):
    return {k: row[k] for k in ("f1","iou","precision","recall","false_positive_rate")}


base=read(Path("artifacts/change-training/metrics.json"))
report=["# FORGE-EARTH 연구 결과","","## LEVIR-CD 기준 실험",
        "원본 분할 445/64/128쌍, 256×256 타일 7,120/1,024/2,048개. 검증 F1 기준 체크포인트 및 임계값을 선택했다.",
        "이동 평가에는 공통 유효 영역을 사용했다.","",
        "| 모델 | Epoch | Test F1 | IoU | 8px F1 |","|---|---:|---:|---:|---:|"]
summary={}
if base:
    summary["levir"]={}
    for name,row in base.items():
        summary["levir"][name]={"epochs":row["epochs"],"best_epoch":row["best_epoch"],
                               "parameters":row["parameters"],"validation":metrics(row["validation"]),
                               "test":{k:metrics(v) for k,v in row["test"].items()}}
        report.append(f"| {name} | {row['epochs']} | {row['test']['0']['f1']:.4f} | {row['test']['0']['iou']:.4f} | {row['test']['8']['f1']:.4f} |")
report+=["","## 추가 실험",""]
robust=read(ROOT/"vision/robustness.json")
if robust:
    summary["robustness"]=robust
    report+=["T2 밝기 1.3배, Gaussian noise 표준편차 12, 5×5 평균 blur, 1/2·1/4 다운샘플 후 복원. 검증 임계값을 그대로 사용했다.","",
             "| 모델 | 기본 | 밝기 | 노이즈 | Blur | 1/2 | 1/4 |","|---|---:|---:|---:|---:|---:|---:|"]
    for name,conditions in robust.items():
        report.append("| "+name+" | "+" | ".join(f"{row['f1']:.4f}" for row in conditions.values())+" |")
else:
    report.append("강건성 평가 결과 생성 대기 또는 실행 실패. 로컬 로그에서 상태를 확인한다.")
alignment=read(ROOT/"vision/alignment.json")
if alignment:
    summary["alignment"]=alignment
    report+=["","### 정합 보정 비교","위상 상관으로 수평 이동을 추정하고 역이동한다. 양 조건 모두 좌우 16픽셀을 제외했다.","",
             "| 이동량 | 보정 전 F1 | 보정 후 F1 | 이동 추정 정확도 |","|---:|---:|---:|---:|"]
    for shift,row in alignment["shifts"].items():
        report.append(f"| {shift} | {row['uncorrected']['f1']:.4f} | {row['phase_correlation']['f1']:.4f} | {row['phase_correlation']['correct_shift_fraction']:.4f} |")
else:
    report.append("\n정합 보정 결과 생성 대기 또는 실행 실패.")
anomaly=read(ROOT/"vision/anomaly.json")
if anomaly:
    summary["anomaly"]=anomaly
    row=anomaly["test"]
    report+=["","### 이상 점수",f"학습 마스크에서 확인한 정상 특징 셀 {anomaly['normal_train_cells']:,}개로 대각 분산 거리를 추정했다. 검증 정상 점수의 95백분위 임계값을 사용했다. 테스트 변화 대리 라벨에서 AUROC {row['auroc']:.4f}, AP {row['average_precision']:.4f}, F1 {row['f1']:.4f}. 실제 이상 사건 라벨을 확보하지 못한 한계가 있다."]
else:
    report.append("\n이상 점수 결과 생성 대기 또는 실행 실패.")
oscd=read(ROOT/"oscd/metrics.json")
if oscd:
    summary["oscd"]={k:v for k,v in oscd.items() if k!="results"}
    summary["oscd"]["results"]={k:{"validation":metrics(v["validation"]),"test":metrics(v["test"])} for k,v in oscd["results"].items()}
    report+=["","### OSCD", "10 m 정합 밴드 원본을 사용했다. 도시 단위 학습 11·검증 3·테스트 10개, TIFF 라벨 1/2를 PNG와 대조해 비변화/변화로 확인했다.",
             "학습 도시에서 픽셀 표본을 추출한 색상/분광 차이 로지스틱 회귀 기준선이다.",
             "", "| 입력 | Test F1 | IoU |","|---|---:|---:|"]
    for name,row in oscd["results"].items():
        report.append(f"| {name} | {row['test']['f1']:.4f} | {row['test']['iou']:.4f} |")
else:
    report.append("\nOSCD 평가 결과 생성 대기 또는 실행 실패.")
seeds=[]
if base:
    seeds.append({"seed":42,"f1":base["unet-imagenet"]["test"]["0"]["f1"]})
for seed in (43,44):
    row=read(ROOT/f"vision/unet-imagenet-seed{seed}.json")
    if row:
        seeds.append({"seed":seed,"f1":row["test"]["0"]["f1"]})
summary["seeds"]=seeds
report+=["","### 다중 시드",""]
if len(seeds)>1:
    values=[r["f1"] for r in seeds]
    report.append(f"ImageNet U-Net {len(seeds)}회, F1 평균 {statistics.mean(values):.4f}, 표본 표준편차 {statistics.stdev(values):.4f}.")
else:
    report.append("추가 시드 결과 생성 대기 또는 실행 실패.")
vlm=read(ROOT/"vlm/metrics.json")
if vlm:
    summary["vlm"]={k:v for k,v in vlm.items() if k!="training_loss"}
    caption_scores={}
    for name in vlm["conditions"]:
        predictions=read(ROOT/f"vlm/{name}.json")
        if predictions:
            caption_scores[name]=caption_metrics(predictions["predictions"])
    summary["vlm"]["additional_caption_metrics"]=caption_scores
    report+=["","### Qwen3-VL 변화 설명",f"LEVIR-CC 학습 {vlm['train_examples']}·검증 {vlm['val_examples']}·테스트 {vlm['test_examples']}개. 4B LoRA 1회 학습과 예측 마스크 입력의 4조건 비교. 토큰 F1과 ROUGE-L은 참조 문장 중 최대 일치값을 예제별 평균했다.",
             "", "| 조건 | Token F1 | ROUGE-L | BLEU-4 | CIDEr |","|---|---:|---:|---:|---:|"]
    for name,row in vlm["conditions"].items():
        extra=caption_scores.get(name,{})
        report.append(f"| {name} | {row['token_f1']:.4f} | {row['rouge_l']:.4f} | {extra.get('bleu4',float('nan')):.4f} | {extra.get('cider',float('nan')):.4f} |")
    report.append("BLEU-4는 corpus clipped precision, CIDEr는 평가 참조 문서의 n-gram IDF를 사용하는 비-D 구현이다.")
else:
    report.append("\nVLM 본학습 및 4조건 비교는 진행 중이거나 오류로 중단됐다.")
    partial={}
    for condition in ("base","base-mask","lora","lora-mask"):
        row=read(ROOT/f"vlm/{condition}.json")
        if row:
            partial[condition]={"examples":row["examples"],**row["means"],**caption_metrics(row["predictions"])}
    if partial:
        summary["vlm_partial"]=partial
        report+=["","완료된 조건의 중간 지표.","","| 조건 | Token F1 | ROUGE-L | BLEU-4 | CIDEr |","|---|---:|---:|---:|---:|"]
        for name,row in partial.items():
            report.append(f"| {name} | {row['token_f1']:.4f} | {row['rouge_l']:.4f} | {row['bleu4']:.4f} | {row['cider']:.4f} |")
audit=read(ROOT/"leakage-audit.json")
if audit:
    summary["leakage_audit"]=audit
    report+=["","### 교차 데이터셋 중복", "정확 RGB 일치 감사 결과를 아래에 기록한다. 지리적 인접성과 근접 중복은 미검증이다.","",
             "| LEVIR-CC 분할 | CD train | CD val | CD test |","|---|---:|---:|---:|"]
    for split,row in audit["cross_dataset_exact_rgb_pair_counts"].items():
        report.append(f"| {split} | {row['train']} | {row['val']} | {row['test']} |")
    report.append(f"캡션 분할 간 정확 일치 이미지 해시 {audit['caption_cross_split_image_hashes']}개.")
else:
    report.append("\n교차 데이터셋 정확 일치 검사 결과 생성 대기 또는 실행 실패.")
integration=read(ROOT/"integration/result.json")
if integration:
    summary["integration"]={k:integration[k] for k in ("detector","threshold_bin","change_detected","changed_fraction","elapsed_seconds")}
    report+=["","### 통합 추론",f"실제 평가 이미지 쌍에서 변화 마스크와 ROI를 생성하고 LoRA 모델의 설명을 저장했다. 검출 면적 비율 {integration['changed_fraction']:.4f}, 실행 시간 {integration['elapsed_seconds']:.2f}초. 원본 이미지와 생성 캡션은 로컬에서 확인한다."]
else:
    report.append("\n통합 CLI 실제 시연 결과 생성 대기 또는 실행 실패.")
report+=["","## 실행 상태","", "| 작업 | 상태 |","|---|---|"]
for name in ("vlm","vision","integration"):
    marker=ROOT/name/"exit"
    status=("정상 종료" if marker.read_text().strip()=="0" else "오류 종료 "+marker.read_text().strip()) if marker.exists() else "실행 중 또는 대기"
    report.append(f"| {name} | {status} |")
report+=["","## 연구 한계","멀티스펙트럼 기준선과 고해상도 심층 모델의 데이터·학습 조건이 다르다. 변화 픽셀을 이상 사건의 대리 라벨로 사용했다. 캡션 자동 텍스트 유사도는 변화의 의미적 사실성을 완전히 측정하지 못한다. VLM 8B 비교와 실제 불규칙 장기 시계열은 미검증이다.",
         "데이터·가중치·원본 영상·캡션은 서버 로컬에 보관한다. 공개 저장소용 결과에는 집계 지표만 포함한다.",
         "[OSCD 출처](https://rcdaudt.github.io/oscd/) · [LEVIR-CD](https://justchenhao.github.io/LEVIR/) · [LEVIR-CC](https://github.com/Chen-Yang-Liu/RSICC)"]
(OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
Path("docs/RESULTS.md").write_text("\n".join(report)+"\n")
print("Exported measured result summary",flush=True)
