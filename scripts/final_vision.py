"""Robustness and normal-feature anomaly experiments on fixed LEVIR-CD splits."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts import train_change as train

OUT = Path("artifacts/final-study/vision")
SOURCE = Path("artifacts/change-training")


def load_model(name, configs):
    settings = configs[name]
    model = train.ChangeNet(False, settings["multiscale"], settings["attention"]).cuda().eval()
    state = torch.load(SOURCE / f"{name}-best.pt", weights_only=True)
    model.load_state_dict(state["model"])
    return model, state["threshold"]


def distort(image, condition, gen):
    if condition == "brightness":
        return (image.float() * 1.3).clamp(0,255)
    if condition == "noise":
        return (image.float() + torch.randn(image.shape, device=image.device, generator=gen)*12).clamp(0,255)
    if condition == "blur":
        return F.avg_pool2d(image.float(),5,1,2,count_include_pad=False)
    if condition == "half-resolution":
        return F.interpolate(F.interpolate(image.float(),scale_factor=.5,mode="area"),
                             size=image.shape[-2:],mode="bilinear",align_corners=False)
    if condition == "quarter-resolution":
        return F.interpolate(F.interpolate(image.float(),scale_factor=.25,mode="area"),
                             size=image.shape[-2:],mode="bilinear",align_corners=False)
    return image


@torch.inference_mode()
def robustness(model, threshold, dataset, condition):
    hist = torch.zeros(512,dtype=torch.long,device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(42)
    for batch in train.loader(dataset):
        batch = batch.cuda()
        a,b = batch[:,:3], batch[:,3:6]
        target = batch[:,6:7].long()-1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(train.normalize(a), train.normalize(distort(b,condition,gen)))
        truth = target[...,8:-8].flatten()
        bins = (logits[...,8:-8].float().sigmoid().flatten()*255).floor().long()
        valid = truth >= 0
        hist += torch.bincount(bins[valid]+256*truth[valid],minlength=512)
    metrics = train.histogram_metrics(hist.cpu().numpy(),threshold)
    return {k:v for k,v in metrics.items() if k not in ("pr_curve","positive_histogram","negative_histogram")}


def horizontal_correction(first,second,max_shift=8):
    a,b=[image.float().mean(1) for image in (first,second)]
    window=torch.hann_window(a.shape[-2],device=a.device)[:,None]*torch.hann_window(a.shape[-1],device=a.device)[None,:]
    a,b=[(image-image.mean((-1,-2),keepdim=True))*window for image in (a,b)]
    cross=torch.fft.rfft2(a)*torch.fft.rfft2(b).conj()
    corr=torch.fft.irfft2(cross/cross.abs().clamp_min(1e-8),s=a.shape[-2:])
    shifts=torch.arange(-max_shift,max_shift+1,device=a.device)
    best=corr[:,0,shifts%a.shape[-1]].argmax(1)
    return shifts[best]


@torch.inference_mode()
def alignment(model,threshold,dataset,shift,correct):
    hist=torch.zeros(512,dtype=torch.long,device="cuda")
    estimated=[]
    for batch in train.loader(dataset):
        batch=batch.cuda()
        a,b=batch[:,:3],train.translate(batch[:,3:6],shift)
        if correct:
            corrections=horizontal_correction(a,b)
            b=torch.cat([train.translate(image[None],int(dx)) for image,dx in zip(b,corrections)])
            estimated.extend(corrections.cpu().tolist())
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(train.normalize(a),train.normalize(b))
        # Both conditions exclude 16 pixels per side, including double-shift padding.
        truth=(batch[:,6:7].long()-1)[...,16:-16].flatten()
        bins=(logits[...,16:-16].float().sigmoid().flatten()*255).floor().long()
        valid=truth>=0
        hist+=torch.bincount(bins[valid]+256*truth[valid],minlength=512)
    row=train.histogram_metrics(hist.cpu().numpy(),threshold)
    result={k:v for k,v in row.items() if k not in ("pr_curve","positive_histogram","negative_histogram")}
    if estimated:
        result["correct_shift_fraction"]=float(np.mean(np.asarray(estimated)==-shift))
    return result


@torch.inference_mode()
def anomaly(model, train_set, val_set, test_set):
    # Normal-only fit uses training-mask-confirmed unchanged 16x16 feature cells.
    def rows(dataset):
        for batch in train.loader(dataset):
            a,b,y = train.batch_data(batch)
            left,right = [model.encoder(x)[2] for x in (a,b)]
            feature = (left-right).abs().permute(0,2,3,1).reshape(-1,left.shape[1])
            changed = F.max_pool2d((y==1).float(),16).flatten().bool()
            valid = ~F.max_pool2d((y<0).float(),16).flatten().bool()
            yield feature[valid].cpu().numpy(), changed[valid].cpu().numpy()

    n, sums, squares = 0,None,None
    for x,y in rows(train_set):
        normal = x[~y].astype(np.float64)
        n += len(normal)
        sums = normal.sum(0) if sums is None else sums+normal.sum(0)
        squares = (normal**2).sum(0) if squares is None else squares+(normal**2).sum(0)
    mean = sums/n
    variance = np.maximum(squares/n-mean**2,1e-5)

    def collect(dataset):
        values,labels = [],[]
        for x,y in rows(dataset):
            values.append(np.mean((x-mean)**2/variance,axis=1))
            labels.append(y)
        return np.concatenate(values),np.concatenate(labels)

    val_scores,val_labels = collect(val_set)
    # Threshold selected with label-free 95th percentile of confirmed-normal validation cells.
    threshold = float(np.quantile(val_scores[~val_labels],.95))
    result = {"normal_train_cells":n, "feature_channels":len(mean),"threshold":threshold,
              "definition":"mask-confirmed unchanged cells; changed cells are proxy anomalies"}
    for name in ("validation","test"):
        s,y = (val_scores,val_labels) if name=="validation" else collect(test_set)
        predicted = s>=threshold
        result[name] = {**train.measures(int((predicted&y).sum()),int((predicted&~y).sum()),
                                       int((~predicted&y).sum()),int((~predicted&~y).sum())),
                        "auroc":float(roc_auc_score(y,s)),"average_precision":float(average_precision_score(y,s)),
                        "cells":len(s)}
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("TORCH_HOME",str(SOURCE/"torch-cache"))
    torch.set_num_threads(2)
    train_set,val_set,test_set = [train.Tiles(x) for x in ("train","val","test")]
    configs = json.loads((SOURCE/"metrics.json").read_text())
    robustness_path=OUT/"robustness.json"
    results=json.loads(robustness_path.read_text()) if robustness_path.exists() else {}
    for name in ("resnet-siamese","unet-imagenet","unet-attention","unet-attention-shift","unet-ssl"):
        if name in results:
            continue
        model,threshold=load_model(name,configs)
        results[name]={condition:robustness(model,threshold,test_set,condition) for condition in
                       ("clean","brightness","noise","blur","half-resolution","quarter-resolution")}
        train.atomic_json(robustness_path,results)
        print(name,{k:round(v["f1"],4) for k,v in results[name].items()},flush=True)
    if not (OUT/"alignment.json").exists():
        name=max(configs,key=lambda key:configs[key]["validation"]["f1"])
        model,threshold=load_model(name,configs)
        comparisons={}
        for shift in (0,1,2,4,8):
            comparisons[shift]={"uncorrected":alignment(model,threshold,test_set,shift,False),
                                "phase_correlation":alignment(model,threshold,test_set,shift,True)}
        train.atomic_json(OUT/"alignment.json",{"model":name,"common_crop_pixels_each_side":16,"shifts":comparisons})
    if not (OUT/"anomaly.json").exists():
        name=max(configs,key=lambda key:configs[key]["validation"]["f1"])
        model,_=load_model(name,configs)
        train.atomic_json(OUT/"anomaly.json",{"model":name,**anomaly(model,train_set,val_set,test_set)})
    # Two additional independent seeds use the same architecture, data and loss.
    for seed in (43,44):
        train.SEED=seed
        name=f"unet-imagenet-seed{seed}"
        output=OUT/f"{name}.json"
        if output.exists():
            continue
        model,threshold,metrics=train.fit(name,train_set,val_set,loss_kind="bce-dice")
        metrics["seed"]=seed
        metrics["test"]={shift:train.evaluate(model,test_set,shift,threshold) for shift in train.SHIFTS}
        train.atomic_json(output,metrics)


if __name__=="__main__":
    main()
