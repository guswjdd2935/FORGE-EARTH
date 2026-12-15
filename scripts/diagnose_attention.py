"""Compare the pilot attention model with feature-difference bypass, on validation only."""
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from scripts.change_detection import DATA, Siamese, archive_pairs, parse
from scripts.train_change import RUN, histogram_metrics

PILOT = Path("artifacts/change-detection")


def magnitude(features):
    return features.float().square().mean(1).sqrt()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model = Siamese(attention=True).eval()
    model.load_state_dict(torch.load(PILOT / "attention.pt", map_location="cpu", weights_only=True)["model"])
    audit = json.loads((PILOT / "manifest.json").read_text())
    names = [row["source"] for row in audit["val"]["records"]]
    hist = np.zeros((2, 512), dtype=np.int64)
    feature_totals = np.zeros((3, 2))
    feature_counts = np.zeros(2)
    figure = None
    with ZipFile(DATA / "val.zip") as archive:
        pairs = archive_pairs(archive)
        for name in names:
            a, b, truth = parse(archive, pairs[name])
            for y in range(0, 1024, 256):
                for x in range(0, 1024, 256):
                    tile = np.s_[y:y+256, x:x+256]
                    first, second = [torch.from_numpy(image[tile].copy()).permute(2, 0, 1)[None].float()/255 for image in (a, b)]
                    fa, fb = model.encoder(first), model.encoder(second)
                    direct = (fa - fb).abs()
                    qa, qb = [item.flatten(2).transpose(1, 2) for item in (fa, fb)]
                    ca = model.attention(qa, qb, qb, need_weights=False)[0]
                    cb = model.attention(qb, qa, qa, need_weights=False)[0]
                    cross = (qa + ca - qb - cb).abs().transpose(1, 2).reshape_as(direct)
                    gate = model.gate(torch.cat((direct, cross), dim=1)).sigmoid()
                    fused = gate * direct + (1 - gate) * cross
                    target = truth[tile]
                    valid = target >= 0
                    probabilities = []
                    for idx, features in enumerate((fused, direct)):
                        prob = F.interpolate(model.decoder(features), (256, 256), mode="bilinear", align_corners=False).sigmoid()[0, 0]
                        probabilities.append(prob.numpy())
                        bins = np.floor(prob.numpy()[valid] * 255).astype(int)
                        hist[idx] += np.bincount(bins + 256 * target[valid].astype(int), minlength=512)
                    maps = [F.interpolate(magnitude(feat)[:, None], (256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()
                            for feat in (direct, cross, fused)]
                    for label in (0, 1):
                        mask = target == label
                        feature_counts[label] += mask.sum()
                        feature_totals[:, label] += [image[mask].sum() for image in maps]
                    if figure is None and (target == 1).sum() >= 200:
                        query = int(F.avg_pool2d(torch.from_numpy((target == 1).astype(np.float32))[None, None], 8).argmax())
                        attn = model.attention(qa[:, query:query+1], qb, qb, average_attn_weights=True)[1]
                        figure = (name, [first[0].permute(1, 2, 0), second[0].permute(1, 2, 0), target,
                                         *maps, attn[0, 0].reshape(32, 32), probabilities[0], probabilities[0] >= .15])
    results = {name: histogram_metrics(row) for name, row in zip(("fused", "feature_difference_bypass"), hist)}
    results["feature_means_negative_positive"] = dict(zip(("direct", "cross", "fused"),
                                                         (feature_totals / feature_counts).tolist()))
    results["scope"] = "Pilot validation only. Bypass keeps checkpoint and decoder fixed."
    (RUN / "pilot-attention-diagnostic.json").write_text(json.dumps(results, indent=2)+"\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, row in zip(("fused", "feature_difference_bypass"), hist):
        curve = results[name]["pr_curve"]
        axes[0].plot([p["recall"] for p in curve], [p["precision"] for p in curve], label=name)
        if name == "fused":
            for label, counts in zip(("unchanged", "changed"), row.reshape(2, 256)):
                axes[1].plot(np.arange(256)/255, counts/counts.sum(), label=label)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Validation PR")
    axes[1].set(xlabel="Predicted probability", ylabel="Within-class fraction", title="Fused confidence")
    for ax in axes:
        ax.legend()
    fig.savefig(RUN / "pilot-attention-pr.png", dpi=140, bbox_inches="tight")
    if figure:
        name, panels = figure
        fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        fig.suptitle(f"Validation tile from {name}")
        titles = ("T1", "T2", "Ground truth", "Feature difference", "Context difference", "Fused feature",
                  "T1 positive query on T2", "Predicted probability", "Predicted mask at 0.15")
        for ax, title, panel in zip(axes.flat, titles, panels):
            ax.imshow(panel, cmap="magma")
            ax.set_title(title)
            ax.axis("off")
        fig.savefig(RUN / "pilot-attention-features.png", dpi=140, bbox_inches="tight")
    print({name: round(results[name]["average_precision_binned"], 5)
           for name in ("fused", "feature_difference_bypass")}, flush=True)


if __name__ == "__main__":
    main()
