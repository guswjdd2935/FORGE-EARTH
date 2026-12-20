"""Download pinned OSCD mirror archives with SHA-256 verification."""
import hashlib
from pathlib import Path
import subprocess
from urllib.parse import quote

ROOT = Path("datasets/oscd")
BASE = "https://huggingface.co/datasets/hkristen/oscd/resolve/4958d786c1389ede1511d91a6ecf1a75c4074933/"
FILES = {
    "Images": "940b87887511058a933e67cd6d0e43e2eb825a55d8e79a50983dee7f23003656",
    "Train Labels": "89fb54cd12ad0dbea6c447528139dec305b865294215434bf6dd170fb8fd3ca5",
    "Test Labels": "2e195eaa1b788b99fa93ea8073e3780bc0b763000b0c49dbf70548acf1e5d67d",
}
for key, digest in FILES.items():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / (key + ".zip")
    if not path.exists():
        temp = path.with_suffix(".partial")
        url = BASE + quote("Onera Satellite Change Detection dataset - " + key + ".zip")
        subprocess.run(["curl","-fL","--retry","2","--max-time","900","-C","-","-o",str(temp),url],check=True)
    else:
        temp = path
    h = hashlib.sha256()
    with temp.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"Invalid checksum: {temp}")
    if temp != path:
        temp.replace(path)
    print(path, "verified", flush=True)
