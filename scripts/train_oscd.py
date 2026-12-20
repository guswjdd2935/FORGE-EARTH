"""Deep RGB and 13-band Siamese U-Net on the same city-separated OSCD split."""
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader

from scripts.evaluate_oscd import cities,BANDS
from scripts.train_change import atomic_json,save,criterion,histogram_metrics

OUT=Path("artifacts/extensions/oscd")
SIZE=128
BATCH=8
EPOCHS=40


class Tiles(Dataset):
    def __init__(self,records):
        self.records=records
        self.tiles=[]
        for name, a,b,y in records:
            for row in range(0,y.shape[0],SIZE):
                for col in range(0,y.shape[1],SIZE):
                    self.tiles.append((name,row,col))
        self.index={r[0]:r[1:] for r in records}
    def __len__(self):
        return len(self.tiles)
    def __getitem__(self,index):
        name,row,col=self.tiles[index]
        a,b,y=self.index[name]
        region=np.s_[row:row+SIZE,col:col+SIZE]
        height,width=y[region].shape
        pad=((0,SIZE-height),(0,SIZE-width))
        x=np.stack([np.pad(data[region],pad+((0,0),),mode="edge").transpose(2,0,1) for data in (a,b)])
        target=np.pad(y[region],pad,constant_values=-1)
        return torch.from_numpy(x),torch.from_numpy(target[None])


def block(ci,co):
    return nn.Sequential(nn.Conv2d(ci,co,3,padding=1,bias=False),nn.GroupNorm(8,co),nn.GELU(),
                         nn.Conv2d(co,co,3,padding=1,bias=False),nn.GroupNorm(8,co),nn.GELU())


class SiameseUNet(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.enc=nn.ModuleList([block(channels,32),block(32,64),block(64,128),block(128,256)])
        self.dec=nn.ModuleList([block(384,128),block(192,64),block(96,32)])
        self.head=nn.Conv2d(32,1,1)
    def forward(self,a,b):
        x=torch.cat((a,b))
        diffs=[]
        for layer in self.enc:
            x=layer(x)
            fa,fb=x.chunk(2)
            diffs.append((fa-fb).abs())
            if layer is not self.enc[-1]:
                x=F.max_pool2d(x,2)
        x=diffs[-1]
        for layer,diff in zip(self.dec,reversed(diffs[:-1])):
            x=layer(torch.cat((F.interpolate(x,size=diff.shape[-2:],mode="bilinear",align_corners=False),diff),1))
        return self.head(x)


def loader(data,shuffle=False,seed=42):
    return DataLoader(data,batch_size=BATCH,shuffle=shuffle,num_workers=2,pin_memory=True,generator=torch.Generator().manual_seed(seed))


def moments(records):
    count=0
    sums=np.zeros(len(BANDS))
    squares=np.zeros(len(BANDS))
    for name,a,b,target in records:
        valid=target>=0
        for image in (a,b):
            x=image[valid].astype(np.float64)
            count+=len(x)
            sums+=x.sum(0)
            squares+=(x*x).sum(0)
    mean=sums/count
    sigma=np.sqrt(np.maximum(squares/count-mean*mean,1e-8))
    return mean,sigma


@torch.inference_mode()
def evaluate(model,data,channels,mean,sigma,threshold=None):
    model.eval()
    hist=torch.zeros(512,dtype=torch.long,device="cuda")
    for pair,y in loader(data):
        pair=(pair[:,:,:channels].cuda()-mean)/sigma
        target=y.cuda().flatten().long()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(pair[:,0],pair[:,1])
        bins=(logits.float().sigmoid().flatten()*255).floor().long()
        valid=target>=0
        hist+=torch.bincount(bins[valid]+256*target[valid],minlength=512)
    return histogram_metrics(hist.cpu().numpy(),threshold)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"metrics.json").exists():
        return
    torch.set_num_threads(2)
    val_names={"beihai","bordeaux","rennes"}
    groups={name:[] for name in ("train","val","test")}
    for city,split,a,b,y in cities(spatial=True):
        key="test" if split=="Test Labels" else "val" if city in val_names else "train"
        groups[key].append((city,a,b,y))
    assert [len(groups[k]) for k in groups]==[11,3,10]
    mean,sigma=moments(groups["train"])
    train,val,test=[Tiles(groups[k]) for k in groups]
    print("OSCD tiles",len(train),len(val),len(test),flush=True)
    results={}
    for name,channels in (("rgb",3),("all-13-bands",13)):
        result_path=OUT/f"{name}.json"
        if result_path.exists():
            results[name]=json.loads(result_path.read_text())
            continue
        torch.manual_seed(42)
        model=SiameseUNet(channels).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4)
        mu=torch.tensor(mean[:channels],device="cuda",dtype=torch.float32)[None,None,:,None,None]
        sd=torch.tensor(sigma[:channels],device="cuda",dtype=torch.float32)[None,None,:,None,None]
        history=[]
        best=-1
        stale=0
        last=OUT/f"{name}-last.pt"
        best_path=OUT/f"{name}-best.pt"
        if last.exists():
            state=torch.load(last,weights_only=True)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            best,history,stale=state["best"],state["history"],state["stale"]
        for epoch in range(len(history),EPOCHS):
            if epoch>=30 and stale>=7:
                break
            model.train()
            begin=time.monotonic()
            running=0.
            steps=0
            for pair,y in loader(train,True,42+epoch):
                pair=(pair[:,:,:channels].cuda()-mu)/sd
                target=y.cuda().float()
                if not (target>=0).any():
                    continue
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=model(pair[:,0],pair[:,1])
                loss=criterion(logits,target,"bce-dice",None)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                loss.backward()
                opt.step()
                running+=float(loss.detach())
                steps+=1
            validation=evaluate(model,val,channels,mu,sd)
            row={"epoch":epoch+1,"loss":running/steps,"seconds":time.monotonic()-begin,
                 "validation_f1":validation["f1"]}
            history.append(row)
            if validation["f1"]>best:
                best,stale=validation["f1"],0
                save(best_path,{"model":model.state_dict(),"threshold":validation["threshold_bin"],"validation":validation,"epoch":epoch+1})
            else:
                stale+=1
            save(last,{"model":model.state_dict(),"optimizer":opt.state_dict(),"history":history,"best":best,"stale":stale})
            atomic_json(OUT/f"{name}-history.json",history)
            print(name,row,flush=True)
        ckpt=torch.load(best_path,weights_only=True)
        model.load_state_dict(ckpt["model"])
        result={"epochs":len(history),"best_epoch":ckpt["epoch"],"parameters":sum(p.numel() for p in model.parameters()),
                "validation":ckpt["validation"],"test":evaluate(model,test,channels,mu,sd,ckpt["threshold"])}
        atomic_json(result_path,result)
        results[name]=result
    atomic_json(OUT/"metrics.json",{"split":{k:[r[0] for r in v] for k,v in groups.items()},
                                    "tiles":dict(zip(groups,(len(train),len(val),len(test)))),
                                    "train_mean":mean.tolist(),"train_std":sigma.tolist(),"results":results})


if __name__=="__main__":
    main()
