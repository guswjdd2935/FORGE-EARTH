"""Generate aggregate research figures from exported metrics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("docs/results")
data=json.loads((ROOT/"summary.json").read_text())
if data.get("levir"):
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    for name,record in data["levir"].items():
        shifts=sorted(record["test"],key=int)
        ax.plot(list(map(int,shifts)),[record["test"][s]["f1"] for s in shifts],marker="o",label=name)
    ax.set(xlabel="Horizontal displacement (pixels)",ylabel="Change-class F1",xticks=[0,1,2,4,8],ylim=(0,1))
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig(ROOT/"misalignment.png",dpi=160)
    plt.close(fig)
if data.get("robustness"):
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    names=list(data["robustness"])
    conditions=list(data["robustness"][names[0]])
    for name in names:
        ax.plot(conditions,[data["robustness"][name][c]["f1"] for c in conditions],marker="o",label=name)
    ax.set(ylabel="Change-class F1",ylim=(0,1))
    ax.tick_params(axis="x",rotation=15)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig(ROOT/"robustness.png",dpi=160)
    plt.close(fig)
