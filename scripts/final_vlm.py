"""Train and evaluate a small, fixed LEVIR-CC LoRA experiment."""
import io
import json
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from scripts.vlm_smoke import messages, pixel_change_roi
from scripts.train_change import ChangeNet, normalize, atomic_json, save

OUT = Path("artifacts/final-study/vlm")
PREP = Path("artifacts/vlm-prep")
SEED = 42


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def score(text, references):
    pred = tokens(text)
    counts = Counter(pred)
    scores = []
    for ref in references:
        gold = tokens(ref)
        overlap = sum((counts & Counter(gold)).values())
        row = [0] * (len(gold) + 1)
        for word in pred:
            previous = row.copy()
            for i, target in enumerate(gold, 1):
                row[i] = previous[i-1]+1 if word == target else max(previous[i], row[i-1])
        denominator = max(1, len(pred)+len(gold))
        scores.append((2*overlap/denominator, 2*row[-1]/denominator))
    return {"token_f1": max(x[0] for x in scores), "rouge_l": max(x[1] for x in scores)}


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "metrics.json").exists():
        return
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    source = [json.loads(row) for row in (PREP / "captions.jsonl").read_text().splitlines()]
    rng = random.Random(SEED)
    splits = {}
    for name, count in (("train", 1024), ("val", 64), ("test", 128)):
        rows = [row for row in source if row["split"] == name]
        rng.shuffle(rows)
        splits[name] = rows[:count]
    atomic_json(OUT / "split.json", {k: [r["id"] for r in v] for k,v in splits.items()})
    archive = ZipFile("datasets/levir-cc/source.zip")
    mapping = {tuple(Path(name).parts[-2:]): name for name in archive.namelist()
               if Path(name).suffix.lower() in {".png", ".jpg"}}

    def pair(row):
        return [Image.open(io.BytesIO(archive.read(mapping[tuple(Path(p).parts)]))).convert("RGB").resize((256,256))
                for p in row["images"]]

    # Select detector by existing validation F1 only.
    all_metrics = json.loads(Path("artifacts/change-training/metrics.json").read_text())
    detector_name = max(all_metrics, key=lambda name: all_metrics[name]["validation"]["f1"])
    cfg = all_metrics[detector_name]
    detector = ChangeNet(False, cfg["multiscale"], cfg["attention"]).cuda().eval()
    checkpoint = torch.load(Path("artifacts/change-training") / f"{detector_name}-best.pt", weights_only=True)
    detector.load_state_dict(checkpoint["model"])
    threshold = checkpoint["threshold"]

    @torch.inference_mode()
    def mask_for(a,b):
        images = [normalize(torch.from_numpy(np.asarray(im).copy()).permute(2,0,1)[None].cuda()) for im in (a,b)]
        return (detector(*images).sigmoid()[0,0]*255).floor().ge(threshold).cpu().numpy()

    processor = AutoProcessor.from_pretrained(PREP / "model", local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(PREP / "model", dtype=torch.bfloat16,
                                                            local_files_only=True).cuda()

    def encode(a,b,caption=None,mask=None):
        return processor.apply_chat_template(messages(a,b,caption,mask), tokenize=True, return_dict=True,
                                             return_tensors="pt", add_generation_prompt=caption is None).to("cuda")

    def supervised_loss(row):
        a,b = pair(row)
        prompt = encode(a,b)
        batch = encode(a,b,row["captions"][0])
        offset = prompt.input_ids.shape[1]
        if not torch.equal(batch.input_ids[:,:offset],prompt.input_ids):
            raise ValueError("Assistant token alignment failed")
        labels = batch.input_ids.clone()
        labels[:,:offset] = -100
        return model(**batch, labels=labels).loss

    def evaluate(name, use_mask, rows):
        path = OUT / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())
        model.eval()
        data = []
        with torch.inference_mode():
            for row in rows:
                a,b = pair(row)
                mask = mask_for(a,b) if use_mask else None
                prompt = encode(a,b,mask=mask)
                result = model.generate(**prompt, max_new_tokens=48, do_sample=False)
                caption = processor.batch_decode(result[:,prompt.input_ids.shape[1]:],skip_special_tokens=True)[0]
                data.append({"id":row["id"],"prediction":caption,"references":row["captions"],**score(caption,row["captions"]),
                             "roi":pixel_change_roi(mask) if mask is not None else None,
                             "changed_fraction":float(mask.mean()) if mask is not None else None})
        report = {"examples":len(data),"means":{k:float(np.mean([r[k] for r in data])) for k in ("token_f1","rouge_l")},
                  "predictions":data}
        atomic_json(path,report)
        print(name, report["means"],flush=True)
        return report

    results = {}
    for name, mask in (("base",False),("base-mask",True)):
        results[name] = evaluate(name,mask,splits["test"])["means"]
    model = get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5)
    checkpoint_file = OUT / "last.pt"
    history = []
    start = 0
    if checkpoint_file.exists():
        state = torch.load(checkpoint_file,weights_only=True)
        model.load_state_dict(state["adapter"],strict=False)
        opt.load_state_dict(state["optimizer"])
        start,history = state["step"],state["history"]
    model.train()
    for index,row in enumerate(splits["train"][start:],start):
        loss = supervised_loss(row)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite caption loss")
        (loss / 8).backward()
        history.append(float(loss.detach()))
        if (index+1)%8 == 0 or index+1 == len(splits["train"]):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if (index+1)%64 == 0:
            trainable = {k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad}
            save(checkpoint_file,{"adapter":trainable,"optimizer":opt.state_dict(),"step":index+1,"history":history})
            print("vlm step",index+1,"mean loss",float(np.mean(history[-64:])),flush=True)
    model.save_pretrained(OUT / "adapter")
    model.eval()
    with torch.no_grad():
        val_loss = float(np.mean([float(supervised_loss(row)) for row in splits["val"]]))
    for name, mask in (("lora",False),("lora-mask",True)):
        results[name] = evaluate(name,mask,splits["test"])["means"]
    atomic_json(OUT / "metrics.json",{"train_examples":len(history),"val_examples":len(splits["val"]),
                                    "validation_loss":val_loss,"test_examples":len(splits["test"]),
                                    "detector":detector_name,"detector_threshold_bin":threshold,
                                    "training_loss":history,"conditions":results,
                                    "peak_mib":torch.cuda.max_memory_allocated()/2**20})


if __name__ == "__main__":
    main()
