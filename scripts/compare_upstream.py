"""Train official BIT/STANet architectures with FORGE-EARTH's held-out split."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import types

import torch
from torch import nn
from torch.nn import functional as F

from scripts import train_change as shared

OUT=Path("artifacts/extensions/upstream")
VENDOR=Path("artifacts/extensions/vendor")
CACHE=Path("artifacts/change-training/torch-cache").resolve()
EPOCHS=30


def build(name):
    root=VENDOR/("BIT_CD" if name=="bit" else "STANet")
    sys.path.insert(0,str(root.resolve()))
    # Upstream BIT references the torchvision interface removed in newer releases.
    if name=="bit":
        compat=types.ModuleType("torchvision.models.utils")
        compat.load_state_dict_from_url=torch.hub.load_state_dict_from_url
        sys.modules[compat.__name__]=compat
        from models.networks import BASE_Transformer
        model=BASE_Transformer(input_nc=3,output_nc=2,with_pos="learned",resnet_stages_num=4,
                               token_len=4,enc_depth=1,dec_depth=8,decoder_dim_head=8)

        class BIT(nn.Module):
            def __init__(self,network):
                super().__init__()
                self.network=network
            def forward(self,a,b):
                logits=self.network(a,b)
                return logits[:,1:2]-logits[:,:1]
        return BIT(model)

    from models.backbone import define_F,CDSA

    class STANet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=define_F(3,64,type="mynet3")
            self.attention=CDSA(64,ds=1,mode="PAM")
        def forward(self,a,b):
            fa,fb=self.attention(self.encoder(a),self.encoder(b))
            distance=torch.linalg.vector_norm(fa-fb,dim=1,keepdim=True)
            distance=F.interpolate(distance,size=a.shape[-2:],mode="bilinear",align_corners=True)
            # Map distance to a monotone logit for shared threshold/metric interface.
            return (distance-1)*4
    return STANet()


def loss_for(name,logits,target):
    if name=="bit":
        return shared.criterion(logits,target,"bce-dice",None)
    distance=(logits.float()/4+1)[target>=0]
    labels=target[target>=0]
    normal=labels==0
    changed=labels==1
    return (distance[normal].square().sum()/normal.sum().clamp_min(1)
            +(2-distance[changed]).clamp_min(0).square().sum()/changed.sum().clamp_min(1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("bit","stanet"))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    name=args.model
    os.environ.setdefault("TORCH_HOME",str(CACHE))
    torch.hub.set_dir(str(CACHE/"hub"))
    torch.manual_seed(42)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/f"{name}.json").exists() and not args.smoke:
        return
    model=build(name).cuda()
    if args.smoke:
        model.eval()
        x=torch.randn(2,3,256,256,device="cuda")
        with torch.no_grad():
            result=model(x,x)
        assert result.shape==(2,1,256,256)
        print(name,"smoke",result.shape,flush=True)
        return
    train,val,test=[shared.Tiles(split) for split in ("train","val","test")]
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4)
    last=OUT/f"{name}-last.pt"
    best_path=OUT/f"{name}-best.pt"
    history=[]
    best=-1
    if last.exists():
        ckpt=torch.load(last,weights_only=True)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        history=ckpt["history"]
        best=ckpt["best"]
    for epoch in range(len(history),EPOCHS):
        torch.manual_seed(42+epoch)
        model.train()
        begin=time.monotonic()
        total=0.
        steps=0
        for batch in shared.loader(train,shuffle=True,seed=42+epoch,batch=8):
            a,b,y=shared.batch_data(batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(a,b)
            loss=loss_for(name,logits[...,8:-8],y[...,8:-8])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            opt.step()
            total+=float(loss.detach())
            steps+=1
        elapsed=time.monotonic()-begin
        validation=shared.evaluate(model,val)
        row={"epoch":epoch+1,"loss":total/steps,"seconds":elapsed,"validation_f1":validation["f1"]}
        history.append(row)
        if validation["f1"]>best:
            best=validation["f1"]
            shared.save(best_path,{"model":model.state_dict(),"threshold":validation["threshold_bin"],
                                  "epoch":epoch+1,"validation":validation})
        shared.save(last,{"model":model.state_dict(),"optimizer":opt.state_dict(),"history":history,"best":best})
        shared.atomic_json(OUT/f"{name}-history.json",history)
        print(name,row,flush=True)
    state=torch.load(best_path,weights_only=True)
    model.load_state_dict(state["model"])
    result={"epochs":len(history),"best_epoch":state["epoch"],"parameters":sum(p.numel() for p in model.parameters()),
            "validation":state["validation"],"test":{shift:shared.evaluate(model,test,shift,state["threshold"]) for shift in shared.SHIFTS}}
    shared.atomic_json(OUT/f"{name}.json",result)


if __name__=="__main__":
    main()
