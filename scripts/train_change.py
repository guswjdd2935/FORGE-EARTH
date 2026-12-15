"""Full LEVIR-CD training and validation under a shared experiment protocol."""
import hashlib
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from scripts.change_detection import DATA, SHIFTS, archive_pairs, measures, parse

RUN = Path("artifacts/change-training")
SIZE = 256
BATCH = 16
SEED = 42
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def save(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def prepare():
    owner = {}
    report = {}
    for split, count in (("train", 445), ("val", 64), ("test", 128)):
        cache = RUN / f"{split}.npy"
        manifest = RUN / f"{split}-sources.json"
        if not cache.exists() or not manifest.exists():
            with ZipFile(DATA / f"{split}.zip") as archive:
                pairs = archive_pairs(archive)
                if len(pairs) != count:
                    raise ValueError(f"Unexpected {split} count {len(pairs)}")
                tmp = cache.with_suffix(".tmp")
                store = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                                 shape=(count, 7, 1024, 1024))
                rows = []
                for index, name in enumerate(sorted(pairs)):
                    a, b, mask = parse(archive, pairs[name], ignored=(156, 254))
                    store[index, :3] = a.transpose(2, 0, 1)
                    store[index, 3:6] = b.transpose(2, 0, 1)
                    store[index, 6] = mask + 1
                    hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in (a, b)]
                    rows.append({"source": name, "hashes": hashes,
                                 "changed": int((mask == 1).sum()), "ignored": int((mask < 0).sum())})
                store.flush()
                del store
                tmp.replace(cache)
                atomic_json(manifest, rows)
        rows = json.loads(manifest.read_text())
        if len(rows) != count:
            raise ValueError(f"Invalid cached manifest for {split}")
        for row in rows:
            for digest in row["hashes"]:
                if owner.setdefault(digest, split) != split:
                    raise ValueError("Exact source image duplicated across splits")
        valid = count * 1024**2 - sum(x["ignored"] for x in rows)
        report[split] = {"pairs": count, "tiles": count * 16, "ignored": count * 1024**2 - valid,
                         "changed_fraction": sum(x["changed"] for x in rows) / valid}
        print(f"{split}: {report[split]}", flush=True)
    atomic_json(RUN / "data-audit.json", report)


class Tiles(Dataset):
    def __init__(self, split):
        self.arrays = np.load(RUN / f"{split}.npy", mmap_mode="r")

    def __len__(self):
        return len(self.arrays) * 16

    def __getitem__(self, index):
        image, tile = divmod(index, 16)
        row, col = divmod(tile, 4)
        sample = self.arrays[image, :, row*SIZE:(row+1)*SIZE, col*SIZE:(col+1)*SIZE]
        return torch.from_numpy(sample.copy())


class Encoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.levels = nn.ModuleList([base.layer1, base.layer2, base.layer3, base.layer4])

    def forward(self, x):
        x = self.stem(x)
        out = []
        for level in self.levels:
            x = level(x)
            out.append(x)
        return out


def conv(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                         nn.GroupNorm(8, out_channels), nn.GELU())


def up(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


class ChangeNet(nn.Module):
    def __init__(self, pretrained=False, multiscale=True, attention=False):
        super().__init__()
        self.encoder = Encoder(pretrained)
        self.multiscale = multiscale
        self.bottleneck = conv(512, 128)
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True) if attention else None
        self.attn_projection = nn.Conv2d(512, 128, 1) if attention else None
        self.context_out = nn.Conv2d(128, 128, 1, bias=False) if attention else None
        self.context_gate = nn.Parameter(torch.tensor(-2.0)) if attention else None
        self.decoder = nn.ModuleList([conv(384, 128), conv(256, 64), conv(128, 64)]) if multiscale else nn.ModuleList()
        self.head = nn.Conv2d(64 if multiscale else 128, 1, 1)

    def forward(self, a, b):
        left, right = zip(*(feature.chunk(2) for feature in self.encoder(torch.cat((a, b)))))
        x = self.bottleneck((left[-1] - right[-1]).abs())
        if self.attn is not None:
            sa, sb = [self.attn_projection(z).flatten(2).transpose(1, 2) for z in (left[-1], right[-1])]
            ca = self.attn(sa, sb, sb, need_weights=False)[0]
            cb = self.attn(sb, sa, sa, need_weights=False)[0]
            context = (ca - cb).abs().transpose(1, 2).reshape_as(x)
            x = x + self.context_gate.sigmoid() * self.context_out(context)
        for block, fa, fb in zip(self.decoder, reversed(left[:-1]), reversed(right[:-1])):
            difference = (fa - fb).abs()
            x = block(torch.cat((up(x, difference.shape[-2:]), difference), dim=1))
        return up(self.head(x), a.shape[-2:])

def normalize(a):
    return (a.float() / 255 - a.new_tensor(MEAN, dtype=torch.float32)[None, :, None, None]) / a.new_tensor(STD, dtype=torch.float32)[None, :, None, None]


def translate(x, dx):
    if dx > 0:
        return F.pad(x[..., :-dx], (dx, 0))
    if dx < 0:
        return F.pad(x[..., -dx:], (0, -dx))
    return x


def batch_data(batch, dx=0):
    batch = batch.cuda(non_blocking=True)
    return normalize(batch[:, :3]), translate(normalize(batch[:, 3:6]), dx), batch[:, 6:7].float() - 1


def criterion(logits, target, kind, pos_weight):
    valid = target >= 0
    logits, target = logits.float()[valid], target[valid]
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none",
                                              pos_weight=pos_weight if kind == "weighted-bce" else None)
    if kind == "focal":
        pt = torch.exp(-bce)
        return ((1 - pt).square() * bce).mean()
    if kind == "bce-dice":
        prob = logits.sigmoid()
        return bce.mean() + 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
    return bce.mean()


def loader(dataset, shuffle=False, seed=SEED, batch=BATCH):
    return DataLoader(dataset, batch_size=batch, num_workers=2, pin_memory=True, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def evaluate(model, dataset, dx=0, threshold=None):
    model.eval()
    hist = torch.zeros(512, dtype=torch.int64, device="cuda")
    for batch in loader(dataset):
        a, b, target = batch_data(batch, dx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(a, b)
        # Crop the same region for every model and every displacement.
        truth = target[..., 8:-8].flatten().int()
        bins = (logits[..., 8:-8].float().sigmoid().flatten() * 255).floor().long()
        valid = truth >= 0
        hist += torch.bincount(bins[valid] + 256 * truth[valid], minlength=512)
    return histogram_metrics(hist.cpu().numpy(), threshold)


def histogram_metrics(hist, threshold=None):
    negative, positive = hist.reshape(2, 256)
    fp, tp = negative[::-1].cumsum()[::-1], positive[::-1].cumsum()[::-1]
    curve = [measures(int(t), int(f), int(positive.sum()-t), int(negative.sum()-f)) for t, f in zip(tp, fp)]
    index = max(range(256), key=lambda i: (curve[i]["f1"], i)) if threshold is None else threshold
    recall = np.asarray([r["recall"] for r in curve])[::-1]
    precision = np.asarray([r["precision"] for r in curve])[::-1]
    return {"threshold_bin": index, "threshold": index / 255, **curve[index],
            "average_precision_binned": float(np.dot(np.diff(np.r_[0, recall]), precision)),
            "positive_histogram": positive.tolist(), "negative_histogram": negative.tolist(),
            "pr_curve": [{"threshold": i / 255, "precision": v["precision"], "recall": v["recall"]}
                         for i, v in enumerate(curve)]}


def views(rgb):
    # Independently perturb each view of one timestamp, without pairing changed scenes.
    x = rgb.clone()
    if random_flag():
        x = x.flip((-1,))
    if random_flag():
        x = x.flip((-2,))
    x = torch.rot90(x, int(torch.randint(0, 4, ()).item()), (-2, -1))
    scale = torch.rand((len(x), 3, 1, 1), device=x.device) * .5 + .75
    brightness = torch.rand((len(x), 1, 1, 1), device=x.device) * .3 - .15
    return normalize(((x.float() / 255) * scale + brightness).clamp(0, 1) * 255)


def random_flag():
    return bool(torch.rand(()) < .5)


def ssl_adapt(dataset):
    checkpoint = RUN / "ssl-best.pt"
    if checkpoint.exists():
        return
    torch.manual_seed(SEED)
    encoder = Encoder(True).cuda()
    projection = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 128)).cuda()
    opt = torch.optim.AdamW([*encoder.parameters(), *projection.parameters()], lr=1e-4)
    last = RUN / "ssl-last.pt"
    history = []
    if last.exists():
        state = torch.load(last, weights_only=True)
        encoder.load_state_dict(state["encoder"])
        projection.load_state_dict(state["projection"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
    for epoch in range(len(history), 10):
        torch.manual_seed(SEED + epoch)
        begin = time.monotonic()
        running = torch.zeros((), device="cuda")
        steps = 0
        for batch in loader(dataset, shuffle=True, seed=SEED+epoch):
            x = (batch[:, 3:6] if epoch % 2 else batch[:, :3]).cuda()
            first, second = views(x), views(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = encoder(torch.cat((first, second)))[-1].mean((-1, -2))
                za, zb = F.normalize(projection(features).float(), dim=1).chunk(2)
                logits = za @ zb.T / .1
                label = torch.arange(len(za), device=za.device)
                loss = (F.cross_entropy(logits.float(), label) + F.cross_entropy(logits.T.float(), label)) / 2
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite InfoNCE")
            loss.backward()
            opt.step()
            running += loss.detach()
            steps += 1
        history.append({"epoch": epoch + 1, "loss": float(running / steps), "seconds": time.monotonic()-begin})
        save(last, {"encoder": encoder.state_dict(), "projection": projection.state_dict(),
                    "optimizer": opt.state_dict(), "history": history})
        atomic_json(RUN / "ssl-history.json", history)
        print("ssl", history[-1], flush=True)
    save(checkpoint, encoder.state_dict())


def fit(name, train, val, *, initialization="imagenet", attention=False, augment=False, multiscale=True, loss_kind="bce-dice", budget=40, min_epochs=30):
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    model = ChangeNet(initialization == "imagenet", multiscale, attention).cuda()
    if initialization == "ssl":
        model.encoder.load_state_dict(torch.load(RUN / "ssl-best.pt", weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    best_path, last_path = (RUN / f"{name}-{suffix}.pt" for suffix in ("best", "last"))
    best, history, stale = -1, [], 0
    if last_path.exists():
        state = torch.load(last_path, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        best, history, stale = state["best"], state["history"], state["stale"]
    fraction = json.loads((RUN / "data-audit.json").read_text())["train"]["changed_fraction"]
    weight = torch.tensor(min(20, (1-fraction)/fraction), device="cuda")
    for epoch in range(len(history), budget):
        if epoch >= min_epochs and stale >= 7:
            break
        torch.manual_seed(SEED + epoch)
        model.train()
        begin = time.monotonic()
        running = torch.zeros((), device="cuda")
        steps = 0
        for batch in loader(train, shuffle=True, seed=SEED+epoch):
            dx = int(torch.randint(-8, 9, ()).item()) if augment else 0
            a, b, target = batch_data(batch, dx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(a, b)
            loss = criterion(logits[..., 8:-8], target[..., 8:-8], loss_kind, weight)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite supervised loss")
            loss.backward()
            opt.step()
            running += loss.detach()
            steps += 1
        elapsed = time.monotonic()-begin
        validation = evaluate(model, val)
        history.append({"epoch": epoch+1, "loss": float(running/steps), "train_seconds": elapsed,
                        "tiles_per_second": len(train)/elapsed, "validation_f1": validation["f1"],
                        "validation_iou": validation["iou"], "threshold": validation["threshold"]})
        if validation["f1"] > best:
            best, stale = validation["f1"], 0
            save(best_path, {"model": model.state_dict(), "threshold": validation["threshold_bin"],
                             "epoch": epoch + 1, "validation": validation})
        else:
            stale += 1
        save(last_path, {"model": model.state_dict(), "optimizer": opt.state_dict(), "best": best,
                         "stale": stale, "history": history})
        atomic_json(RUN / f"{name}-history.json", history)
        print(name, history[-1], flush=True)
    best_state = torch.load(best_path, weights_only=True)
    model.load_state_dict(best_state["model"])
    metadata = {"initialization": initialization, "attention": attention, "augmentation": augment,
                "multiscale": multiscale, "loss": loss_kind, "batch_size": BATCH,
                "epochs": len(history), "best_epoch": best_state["epoch"],
                "parameters": sum(p.numel() for p in model.parameters()), "validation": best_state["validation"],
                "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20}
    return model.eval(), best_state["threshold"], metadata


def sample_prediction(model, dataset, threshold, path):
    for index in range(len(dataset)):
        batch = dataset[index][None]
        if (batch[:, 6] == 2).sum() > 256:
            break
    a, b, target = batch_data(batch)
    with torch.inference_mode():
        prob = model(a, b).sigmoid()[0, 0].cpu().numpy()
    pixels = batch[0].numpy()
    truth = (pixels[6] == 2).astype(np.uint8) * 255
    pred = (np.floor(prob * 255) >= threshold).astype(np.uint8) * 255
    Image.fromarray(np.concatenate([pixels[:3].transpose(1, 2, 0), pixels[3:6].transpose(1, 2, 0),
                                    np.repeat(truth[..., None], 3, 2), np.repeat(pred[..., None], 3, 2)], axis=1)).save(path)


def main():
    os.environ.setdefault("TORCH_HOME", str(RUN / "torch-cache"))
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    prepare()
    train, val, test = [Tiles(split) for split in ("train", "val", "test")]
    selected_loss = min(("weighted-bce", "bce-dice"),
                        key=lambda loss: -fit(f"loss-{loss}", train, val, loss_kind=loss, budget=3, min_epochs=3)[2]["validation"]["f1"])
    atomic_json(RUN / "selected-loss.json", {"loss": selected_loss, "rule": "validation F1 after three epochs"})
    cases = [
        ("resnet-siamese", {"multiscale": False}),
        ("unet-imagenet", {}),
        ("unet-attention", {"attention": True}),
        ("unet-attention-shift", {"attention": True, "augment": True}),
        ("unet-random", {"initialization": "random"}),
        ("unet-ssl", {"initialization": "ssl"}),
    ]
    results = {}
    for name, settings in cases:
        output = RUN / f"{name}-result.json"
        if output.exists():
            results[name] = json.loads(output.read_text())
            continue
        if name == "unet-ssl":
            ssl_adapt(train)
        model, threshold, metadata = fit(name, train, val, loss_kind=selected_loss, **settings)
        metadata["test"] = {shift: evaluate(model, test, shift, threshold) for shift in SHIFTS}
        sample_prediction(model, test, threshold, RUN / f"{name}-prediction.png")
        atomic_json(output, metadata)
        results[name] = metadata
    atomic_json(RUN / "metrics.json", results)


if __name__ == "__main__":
    main()
