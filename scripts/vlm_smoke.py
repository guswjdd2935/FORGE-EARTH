"""Prepare author captions and run an isolated two-image VLM smoke test."""
from collections import Counter
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

DATA = Path("datasets/levir-cc")
RUN = Path("artifacts/vlm-prep")
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def prepare():
    source = json.loads((DATA / "captions.json").read_text())["images"]
    identities, output = {}, []
    for record in source:
        name, split = record["filename"], record["split"]
        if split not in ("train", "val", "test") or name in identities or Path(name).name != name:
            raise ValueError(f"Unexpected or duplicate caption identity: {name}")
        captions = [sentence["raw"].strip() for sentence in record["sentences"]]
        if not captions or not all(captions):
            raise ValueError(f"Missing caption: {name}")
        identities[name] = split
        output.append({"id": name, "split": split, "images": [f"A/{name}", f"B/{name}"], "captions": captions})
    (RUN / "captions.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in output))
    print(f"Validated captions: {dict(Counter(row['split'] for row in output))}", flush=True)


def messages(first, second, caption=None, mask=None):
    content = [{"type": "image", "image": first}, {"type": "image", "image": second}]
    if mask is not None:
        pixels = np.asarray(second.convert("RGB")).copy()
        if mask.shape != pixels.shape[:2] or mask.dtype != np.bool_:
            raise ValueError("Expected a binary predicted mask aligned with the second image")
        pixels[mask] = np.round(.55 * pixels[mask] + .45 * np.array([255, 0, 0])).astype(np.uint8)
        content.append({"type": "image", "image": Image.fromarray(pixels)})
    question = "Describe the visible changes between the first and second satellite images."
    if mask is not None:
        question += " The third image highlights candidate regions from a change model."
    content.append({"type": "text", "text": question})
    result = [{"role": "user", "content": content}]
    if caption:
        result.append({"role": "assistant", "content": [{"type": "text", "text": caption}]})
    return result


def pixel_change_roi(mask):
    points = np.argwhere(mask)
    if not points.size:
        return None
    y0, x0 = points.min(axis=0)
    y1, x1 = points.max(axis=0)
    return int(x0), int(y0), int(x1+1), int(y1+1)


def images():
    with ZipFile(DATA / "source.zip") as archive:
        mapping = {tuple(Path(name).parts[-2:]): name for name in archive.namelist()
                   if Path(name).suffix.lower() in {".png", ".jpg"}}
        for line in (RUN / "captions.jsonl").open():
            row = json.loads(line)
            if row["split"] != "train":
                continue
            locations = [mapping.get(tuple(Path(path).parts)) for path in row["images"]]
            if all(locations):
                pair = [Image.open(io.BytesIO(archive.read(member))).convert("RGB") for member in locations]
                return row, [image.resize((256, 256)) for image in pair]
    raise ValueError("No matching train image pairs in the archive")


def smoke():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    row, (first, second) = images()
    local = RUN / "model"
    processor = AutoProcessor.from_pretrained(local, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(local, dtype=torch.bfloat16,
                                                            local_files_only=True).cuda()

    def encode(conversation, generation=False):
        return processor.apply_chat_template(conversation, tokenize=True, return_dict=True,
                                             return_tensors="pt", add_generation_prompt=generation).to("cuda")

    prompt = encode(messages(first, second), generation=True)
    if len(prompt.image_grid_thw) != 2:
        raise ValueError("Expected two encoded images")
    model.eval()
    with torch.no_grad():
        new = model.generate(**prompt, max_new_tokens=32, do_sample=False)[:, prompt.input_ids.shape[1]:]
    response = processor.batch_decode(new, skip_special_tokens=True)[0]
    batch = encode(messages(first, second, row["captions"][0]))
    offset = prompt.input_ids.shape[1]
    if not torch.equal(batch.input_ids[:, :offset], prompt.input_ids):
        raise ValueError("Training and generation prompts diverged")
    labels = batch.input_ids.clone()
    labels[:, :offset] = -100
    if not (labels != -100).any():
        raise ValueError("No assistant target tokens")
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    loss = model(**batch, labels=labels).loss
    if not torch.isfinite(loss):
        raise RuntimeError("Invalid VLM loss")
    loss.backward()
    if not any(p.grad is not None and bool(torch.isfinite(p.grad).all() & (p.grad != 0).any()) for p in model.parameters() if p.requires_grad):
        raise RuntimeError("No finite LoRA gradient")
    optimizer.step()
    model.save_pretrained(RUN / "smoke-adapter")
    print(response, flush=True)
    (RUN / "smoke.json").write_text(json.dumps({"id": row["id"], "base_response": response,
                                               "loss": float(loss.detach()), "peak_mib": torch.cuda.max_memory_allocated()/2**20},
                                              ensure_ascii=False, indent=2)+"\n")


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=RUN / "model",
                      allow_patterns=["*.json", "*.txt", "*.safetensors"], max_workers=2)


if __name__ == "__main__":
    import sys
    {"prepare": prepare, "download": download, "smoke": smoke}[sys.argv[1]]()
