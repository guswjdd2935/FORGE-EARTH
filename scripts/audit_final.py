"""Audit exact RGB equality across LEVIR-CD tiles and sampled LEVIR-CC pairs."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image

from scripts.train_change import Tiles, atomic_json

OUT=Path("artifacts/final-study")
hashes={}
for split in ("train","val","test"):
    dataset=Tiles(split)
    for index in range(len(dataset)):
        tile=dataset[index].numpy()
        for time in (0,3):
            image=np.ascontiguousarray(tile[time:time+3].transpose(1,2,0))
            key=hashlib.sha256(image.tobytes()).hexdigest()
            hashes.setdefault(key,set()).add(split)
selected=json.loads((OUT/"vlm/split.json").read_text())
rows={row["id"]:row for row in map(json.loads,Path("artifacts/vlm-prep/captions.jsonl").read_text().splitlines())}
owners={}
overlap={}
with ZipFile("datasets/levir-cc/source.zip") as archive:
    index={tuple(Path(n).parts[-2:]):n for n in archive.namelist() if n.endswith((".png",".jpg"))}
    for split,ids in selected.items():
        overlap[split]={k:0 for k in ("train","val","test")}
        for identity in ids:
            seen=set()
            for name in rows[identity]["images"]:
                with Image.open(io.BytesIO(archive.read(index[tuple(Path(name).parts)]))) as im:
                    pixels=np.array(im.convert("RGB").resize((256,256)))
                digest=hashlib.sha256(pixels.tobytes()).hexdigest()
                owners.setdefault(digest,set()).add(split)
                seen.update(hashes.get(digest,set()))
            for owner in seen:
                overlap[split][owner]+=1
result={"samples":{k:len(v) for k,v in selected.items()},"cross_dataset_exact_rgb_pair_counts":overlap,
        "caption_cross_split_image_hashes":sum(len(s)>1 for s in owners.values()),
        "scope":"Exact decoded 256x256 RGB equality, either timestamp. Geographic and near-duplicate overlap unverified."}
atomic_json(OUT/"leakage-audit.json",result)
print(result,flush=True)
