"""LEVIR-CD pilot with held-out evaluation and exact-image leakage checks."""
import hashlib
import io
import json
from pathlib import Path
import random
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

DATA = Path("datasets/levir-cd")
RUN = Path("artifacts/change-detection")
LIMITS = {"train": 20, "val": 8, "test": 12}
SHIFTS = (0, 1, 2, 4, 8)
SEED = 42


def archive_pairs(archive):
    groups = {}
    for member in archive.namelist():
        name = Path(member)
        if name.suffix.lower() == ".png" and name.parent.name in {"A", "B", "label"} and "__MACOSX" not in name.parts:
            group = groups.setdefault(name.stem, {})
            if name.parent.name in group:
                raise ValueError(f"Duplicate archive member for {name}")
            group[name.parent.name] = member
    if not groups or any(set(pair) != {"A", "B", "label"} for pair in groups.values()):
        raise ValueError("Archive lacks complete A/B/label triplets")
    return groups


def parse(archive, pair, ignored=(156,)):
    images = []
    for key in ("A", "B", "label"):
        with Image.open(io.BytesIO(archive.read(pair[key]))) as image:
            images.append(np.array(image.convert("L" if key == "label" else "RGB")))
    first, second, mask = images
    if first.shape != (1024, 1024, 3) or second.shape != first.shape or mask.shape != first.shape[:2]:
        raise ValueError(f"Unexpected image shapes {[image.shape for image in images]}")
    if not np.isin(mask, (0, 1, 255, *ignored)).all():
        raise ValueError("Expected a binary mask")
    return first, second, np.where(np.isin(mask, ignored), -1, mask > 0).astype(np.int8)


def prepare():
    owner = {}
    manifest = {}
    output = {}
    for split, limit in LIMITS.items():
        first, second, masks = [], [], []
        with ZipFile(DATA / f"{split}.zip") as archive:
            groups = archive_pairs(archive)
            names = sorted(groups)
            random.Random(SEED).shuffle(names)
            records = []
            for name in names[:limit]:
                a, b, mask = parse(archive, groups[name])
                hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in (a, b)]
                for digest in hashes:
                    if owner.setdefault(digest, split) != split:
                        raise ValueError("An identical source image occurs in multiple pilot splits")
                records.append({"source": name, "image_hashes": hashes, "changed_pixels": int((mask == 1).sum()),
                                "ignored_pixels": int((mask == -1).sum())})
                for y in range(0, 1024, 256):
                    for x in range(0, 1024, 256):
                        tile = np.s_[y:y + 256, x:x + 256]
                        first.append(a[tile])
                        second.append(b[tile])
                        masks.append(mask[tile])
                if not (RUN / f"{split}-sample.png").exists() and (mask == 1).any():
                    colored = b.copy()
                    colored[mask == 1] = (255, 30, 30)
                    mask_rgb = np.repeat(np.where(mask[:, :, None] < 0, 156, mask[:, :, None] * 255).astype(np.uint8), 3, axis=2)
                    Image.fromarray(np.concatenate((a, b, mask_rgb, colored), axis=1)).resize((1536, 384)).save(RUN / f"{split}-sample.png")
            if not any(record["changed_pixels"] for record in records):
                raise ValueError(f"Pilot has no positive masks in {split}")
            manifest[split] = {"archive_pairs": len(groups), "records": records,
                               "changed_fraction": sum(row["changed_pixels"] for row in records) /
                               sum(1024**2 - row["ignored_pixels"] for row in records)}
        output[split] = TensorDataset(torch.from_numpy(np.stack(first)).permute(0, 3, 1, 2),
                                      torch.from_numpy(np.stack(second)).permute(0, 3, 1, 2),
                                      torch.from_numpy(np.stack(masks))[:, None])
        print(f"{split}: {len(records)} source pairs, {len(output[split])} tiles", flush=True)
    (RUN / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output


class Siamese(nn.Module):
    def __init__(self, attention=False):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.GELU(),
                                     nn.Conv2d(24, 48, 3, 2, 1), nn.GroupNorm(8, 48), nn.GELU(),
                                     nn.Conv2d(48, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.GELU())
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True) if attention else None
        self.gate = nn.Conv2d(128, 64, 1) if attention else None
        self.decoder = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, first, second):
        a, b = self.encoder(first), self.encoder(second)
        diff = (a - b).abs()
        if self.attention is not None:
            seq_a, seq_b = (part.flatten(2).transpose(1, 2) for part in (a, b))
            cross_a = self.attention(seq_a, seq_b, seq_b, need_weights=False)[0]
            cross_b = self.attention(seq_b, seq_a, seq_a, need_weights=False)[0]
            cross = ((seq_a + cross_a) - (seq_b + cross_b)).abs().transpose(1, 2).reshape_as(diff)
            gate = self.gate(torch.cat((diff, cross), dim=1)).sigmoid()
            diff = gate * diff + (1 - gate) * cross
        return F.interpolate(self.decoder(diff), size=first.shape[-2:], mode="bilinear", align_corners=False)


def measures(tp, fp, fn, tn):
    return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "iou": tp / max(1, tp + fp + fn),
            "false_positive_rate": fp / max(1, fp + tn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


@torch.inference_mode()
def scores(model, dataset, thresholds, shift=0):
    totals = torch.zeros((len(thresholds), 4), dtype=torch.int64, device="cuda")
    for first, second, truth in DataLoader(dataset, batch_size=8):
        a, b = first.cuda().float() / 255, second.cuda().float() / 255
        truth = truth.cuda()
        if shift:
            b = F.pad(b[..., :-shift], (shift, 0))
        score = (a - b).abs().mean(dim=1, keepdim=True) if model is None else model(a, b).sigmoid()
        score, truth = score[..., shift:], truth[..., shift:]
        positive, negative = truth == 1, truth == 0
        for idx, threshold in enumerate(thresholds):
            predicted = score >= threshold
            totals[idx] += torch.stack(((predicted & positive).sum(), (predicted & negative).sum(),
                                       (~predicted & positive).sum(), (~predicted & negative).sum()))
    return [measures(*counts) for counts in totals.cpu().tolist()]


def train(model, dataset, attention):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = RUN / ("attention.pt" if attention else "siamese.pt")
    history = []
    if path.exists():
        saved = torch.load(path, weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["history"]
    for epoch in range(len(history), 3):
        begin = time.monotonic()
        loader = DataLoader(dataset, batch_size=8, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED + epoch))
        losses = []
        for first, second, truth in loader:
            a, b, truth = first.cuda().float() / 255, second.cuda().float() / 255, truth.cuda().float()
            opt.zero_grad()
            valid = truth >= 0
            loss = F.binary_cross_entropy_with_logits(model(a, b)[valid], truth[valid],
                                                     pos_weight=torch.tensor(6., device="cuda"))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        elapsed = time.monotonic() - begin
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "seconds": elapsed,
                        "tiles_per_second": len(dataset) / elapsed})
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "history": history}, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(f"{path.stem}: {history[-1]}", flush=True)
    return history


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    data = prepare()
    result = {}
    for name in ("pixel-difference", "siamese", "attention"):
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(SEED)
        model, history = None, []
        if name != "pixel-difference":
            model = Siamese(attention=name == "attention").cuda()
            history = train(model, data["train"], name == "attention")
            model.eval()
        thresholds = np.arange(1, 20) / 20 if model else np.arange(1, 31) / 100
        validation = scores(model, data["val"], thresholds)
        best = max(range(len(validation)), key=lambda idx: validation[idx]["f1"])
        threshold = float(thresholds[best])
        result[name] = {"threshold": threshold, "validation": validation[best], "history": history,
                        "parameters": sum(p.numel() for p in model.parameters()) if model else 0,
                        "test": {shift: scores(model, data["test"], [threshold], shift)[0] for shift in SHIFTS},
                        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
        tmp = RUN / "progress.tmp"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(RUN / "progress.json")
        print(f"{name}: threshold {threshold:.2f}, test F1 {result[name]['test'][0]['f1']:.4f}", flush=True)
    (RUN / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
