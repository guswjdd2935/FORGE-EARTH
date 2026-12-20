"""Validation-selected confidence gating for horizontal registration."""
from pathlib import Path
import json
import torch
from torch.nn import functional as F

from scripts import train_change as shared
from scripts.final_vision import load_model, horizontal_correction

OUT=Path("artifacts/extensions/alignment")
SHIFTS=(0,1,2,4,8)
GATES=(0.,.005,.01,.02,.04,.08,float("inf"))


def edges(image):
    gray=image.float().mean(1,keepdim=True)/255
    dx=gray[...,1:]-gray[...,:-1]
    dy=gray[...,1:,:]-gray[...,:-1,:]
    return torch.cat((F.pad(dx,(0,1)),F.pad(dy,(0,0,0,1))),1)


def proposals(first,second):
    a,b=edges(first),edges(second)
    a=a[...,16:-16,16:-16].flatten(1)
    a=F.normalize(a-a.mean(1,keepdim=True),dim=1)
    scores=[]
    for dx in range(-8,9):
        feature=shared.translate(b,dx)[...,16:-16,16:-16].flatten(1)
        feature=F.normalize(feature-feature.mean(1,keepdim=True),dim=1)
        scores.append((a*feature).sum(1))
    scores=torch.stack(scores,1)
    best,indices=scores.max(1)
    return indices-8,best-scores[:,8]


@torch.inference_mode()
def evaluate(model,threshold,dataset,shift,gates):
    histogram=torch.zeros((len(gates),512),dtype=torch.long,device="cuda")
    correct=torch.zeros(len(gates),device="cuda")
    total=0
    for batch in shared.loader(dataset):
        batch=batch.cuda()
        a,b=batch[:,:3],shared.translate(batch[:,3:6],shift)
        offsets,gain=proposals(a,b)
        variants={}
        truth=(batch[:,6:7].long()-1)[...,16:-16].flatten()
        valid=truth>=0
        for index,gate in enumerate(gates):
            selected=torch.where(gain>gate,offsets,0)
            key=tuple(selected.tolist())
            if key not in variants:
                corrected=torch.cat([shared.translate(x[None],int(dx)) for x,dx in zip(b,selected)])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    out=model(shared.normalize(a),shared.normalize(corrected))
                bins=(out[...,16:-16].float().sigmoid().flatten()*255).floor().long()
                variants[key]=torch.bincount(bins[valid]+256*truth[valid],minlength=512)
            histogram[index]+=variants[key]
            correct[index]+=(selected==-shift).sum()
        total+=len(batch)
    result=[]
    for i,g in enumerate(gates):
        row=shared.histogram_metrics(histogram[i].cpu().numpy(),threshold)
        row={k:row[k] for k in ("f1","iou","precision","recall","false_positive_rate")}
        row["correct_shift_fraction"]=float(correct[i]/total)
        result.append(row)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"metrics.json").exists():
        return
    torch.set_num_threads(2)
    configs=json.loads(Path("artifacts/change-training/metrics.json").read_text())
    name=max(configs,key=lambda key:configs[key]["validation"]["f1"])
    model,threshold=load_model(name,configs)
    val,test=shared.Tiles("val"),shared.Tiles("test")
    validation={shift:evaluate(model,threshold,val,shift,GATES) for shift in SHIFTS}
    baseline=validation[0][-1]["f1"]
    eligible=[i for i in range(len(GATES)) if validation[0][i]["f1"]>=baseline-.01]
    winner=max(eligible,key=lambda i:sum(validation[shift][i]["f1"] for shift in SHIFTS)/len(SHIFTS))
    selected=GATES[winner]
    print("selected gain gate",selected,flush=True)
    results={}
    for shift in SHIFTS:
        before,after=evaluate(model,threshold,test,shift,(float("inf"),selected))
        results[shift]={"baseline":before,"corrected":after}
        print(shift,before["f1"],after["f1"],flush=True)
    shared.atomic_json(OUT/"metrics.json",{"model":name,"gate":None if selected==float("inf") else selected,
                                        "validation_gates":[None if x==float("inf") else x for x in GATES],
                                        "validation":validation,"test":results,
                                        "common_crop":16,"selection":"maximum mean validation F1, clean drop <= 0.01"})


if __name__=="__main__":
    main()
