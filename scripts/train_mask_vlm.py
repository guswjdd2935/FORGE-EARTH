"""Train mask-conditioned caption LoRA with equal sample budget and mask dropout."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import numpy as np
import torch

from scripts.final_vlm import score
from scripts.final_vision import load_model
from scripts.caption_metrics import caption_metrics
from scripts.train_change import normalize,atomic_json,save
from scripts.vlm_smoke import messages,pixel_change_roi

OUT=Path("artifacts/extensions/vlm")
PREP=Path("artifacts/vlm-prep")
OLD=Path("artifacts/final-study/vlm")


def main():
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from peft import LoraConfig,get_peft_model

    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"metrics.json").exists():
        return
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rows={row["id"]:row for row in map(json.loads,(PREP/"captions.jsonl").read_text().splitlines())}
    split=json.loads((OLD/"split.json").read_text())
    subsets={name:[rows[identity] for identity in ids] for name,ids in split.items()}
    for name,records in subsets.items():
        if any(row["split"]!=name for row in records):
            raise ValueError("Caption split mismatch")
    archive=ZipFile("datasets/levir-cc/source.zip")
    mapping={tuple(Path(name).parts[-2:]):name for name in archive.namelist() if Path(name).suffix.lower() in {".png",".jpg"}}

    def pair(row):
        return [Image.open(io.BytesIO(archive.read(mapping[tuple(Path(p).parts)]))).convert("RGB").resize((256,256))
                for p in row["images"]]
    configs=json.loads(Path("artifacts/change-training/metrics.json").read_text())
    detector_name=json.loads((OLD/"metrics.json").read_text())["detector"]
    detector,threshold=load_model(detector_name,configs)

    @torch.inference_mode()
    def mask_for(a,b):
        features=[normalize(torch.from_numpy(np.asarray(im).copy()).permute(2,0,1)[None].cuda()) for im in (a,b)]
        return (detector(*features).sigmoid()[0,0]*255).floor().ge(threshold).cpu().numpy()

    processor=AutoProcessor.from_pretrained(PREP/"model",local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(PREP/"model",dtype=torch.bfloat16,local_files_only=True).cuda()
    # Same base model, LoRA configuration and 1024 examples as previous caption experiment.
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5)

    def encode(a,b,caption=None,mask=None):
        return processor.apply_chat_template(messages(a,b,caption,mask),tokenize=True,return_dict=True,
                                             return_tensors="pt",add_generation_prompt=caption is None).to("cuda")

    def supervised(row,use_mask):
        a,b=pair(row)
        mask=mask_for(a,b) if use_mask else None
        prompt=encode(a,b,mask=mask)
        batch=encode(a,b,row["captions"][0],mask)
        offset=prompt.input_ids.shape[1]
        if not torch.equal(batch.input_ids[:,:offset],prompt.input_ids):
            raise ValueError("Assistant tokens do not align")
        labels=batch.input_ids.clone()
        labels[:,:offset]=-100
        return model(**batch,labels=labels).loss

    last=OUT/"last.pt"
    start=0
    history=[]
    if last.exists():
        state=torch.load(last,weights_only=True)
        model.load_state_dict(state["adapter"],strict=False)
        opt.load_state_dict(state["optimizer"])
        start,history=state["step"],state["history"]
    model.train()
    train=subsets["train"]
    for index,row in enumerate(train[start:],start):
        # Deterministic 50% mask dropout teaches both two- and three-image prompts.
        loss=supervised(row,index%2==0)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite mask-caption loss")
        (loss/8).backward()
        history.append(float(loss.detach()))
        if (index+1)%8==0 or index+1==len(train):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if (index+1)%64==0:
            adapter={k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad}
            save(last,{"adapter":adapter,"optimizer":opt.state_dict(),"step":index+1,"history":history})
            print("mask-aware step",index+1,"loss",float(np.mean(history[-64:])),flush=True)
    model.save_pretrained(OUT/"adapter")

    def evaluate(split_name,use_mask):
        name=f"{split_name}-{'mask' if use_mask else 'plain'}"
        path=OUT/f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())["means"]
        data=[]
        model.eval()
        with torch.inference_mode():
            for row in subsets[split_name]:
                a,b=pair(row)
                mask=mask_for(a,b) if use_mask else None
                prompt=encode(a,b,mask=mask)
                output=model.generate(**prompt,max_new_tokens=48,do_sample=False)
                caption=processor.batch_decode(output[:,prompt.input_ids.shape[1]:],skip_special_tokens=True)[0]
                data.append({"id":row["id"],"prediction":caption,"references":row["captions"],**score(caption,row["captions"]),
                             "roi":pixel_change_roi(mask) if use_mask else None})
        means={k:float(np.mean([row[k] for row in data])) for k in ("token_f1","rouge_l")}
        means.update(caption_metrics(data))
        atomic_json(path,{"means":means,"examples":len(data),"predictions":data})
        print(name,means,flush=True)
        return means

    validation={mode:evaluate("val",mode=="mask") for mode in ("plain","mask")}
    selected=max(validation,key=lambda name:validation[name]["rouge_l"])
    test={mode:evaluate("test",mode=="mask") for mode in ("plain","mask")}
    atomic_json(OUT/"metrics.json",{"train_examples":len(history),"mask_examples":(len(history)+1)//2,
                                    "validation":validation,"test":test,"validation_selected_mode":selected,
                                    "training_loss":history,"detector":detector_name})


if __name__=="__main__":
    main()
