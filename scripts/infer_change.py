"""Infer change masks and descriptions for a pair of aligned RGB satellite images."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from scripts.train_change import ChangeNet, normalize
from scripts.vlm_smoke import messages,pixel_change_roi


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--adapter",type=Path)
    args=parser.parse_args()
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from peft import PeftModel

    first,second=[Image.open(path).convert("RGB") for path in (args.first,args.second)]
    if first.size!=second.size:
        raise ValueError("Both inputs must be aligned on the same pixel grid")
    width,height=first.size
    if width<1 or height<1:
        raise ValueError("Empty image")
    root=Path("artifacts/change-training")
    records=json.loads((root/"metrics.json").read_text())
    chosen=max(records,key=lambda name:records[name]["validation"]["f1"])
    cfg=records[chosen]
    detector=ChangeNet(False,cfg["multiscale"],cfg["attention"]).cuda().eval()
    state=torch.load(root/f"{chosen}-best.pt",weights_only=True)
    detector.load_state_dict(state["model"])
    arrays=[torch.from_numpy(np.asarray(image).copy()).permute(2,0,1)[None].cuda().float() for image in (first,second)]
    padding=(0,(-width)%256,0,(-height)%256)
    arrays=[F.pad(array,padding,mode="replicate") for array in arrays]
    mask=np.zeros((height+padding[3],width+padding[1]),dtype=bool)
    begin=time.monotonic()
    with torch.inference_mode():
        for y in range(0,len(mask),256):
            for x in range(0,mask.shape[1],256):
                tiles=[normalize(array[...,y:y+256,x:x+256]) for array in arrays]
                score=detector(*tiles).sigmoid()[0,0]
                mask[y:y+256,x:x+256]=(score*255).floor().ge(state["threshold"]).cpu().numpy()
    mask=mask[:height,:width]
    args.output.mkdir(parents=True,exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)*255).save(args.output/"mask.png")
    local=Path("artifacts/vlm-prep/model")
    processor=AutoProcessor.from_pretrained(local,local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(local,dtype=torch.bfloat16,local_files_only=True)
    if args.adapter:
        model=PeftModel.from_pretrained(model,args.adapter)
    model.cuda().eval()
    # Reduce VLM input while retaining the original mask in the output.
    size=(min(512,width),min(512,height))
    small_mask=np.asarray(Image.fromarray(mask).resize(size,Image.Resampling.NEAREST),dtype=bool)
    batch=processor.apply_chat_template(messages(first.resize(size),second.resize(size),mask=small_mask),
                                         tokenize=True,return_dict=True,return_tensors="pt",add_generation_prompt=True).to("cuda")
    with torch.inference_mode():
        tokens=model.generate(**batch,max_new_tokens=96,do_sample=False)[:,batch.input_ids.shape[1]:]
    description=processor.batch_decode(tokens,skip_special_tokens=True)[0]
    result={"detector":chosen,"threshold_bin":state["threshold"],"roi_xyxy":pixel_change_roi(mask),
            "change_detected":bool(mask.any()),"changed_fraction":float(mask.mean()),"caption":description,
            "adapter":str(args.adapter) if args.adapter else None,"elapsed_seconds":time.monotonic()-begin}
    (args.output/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
