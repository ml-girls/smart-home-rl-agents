"""Plot train/val loss from an mlx_lm LoRA training log.

Usage: python plot_sft_loss.py sft/v2/sft_train.log sft/v2/sft_loss_qwen3-4b.png
Writes the given image plus a .pdf alongside it.
"""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("out")
ap.add_argument("--title", default="SFT (LoRA) on teacher trajectories — Qwen3-4B-Instruct")
args = ap.parse_args()

text = re.sub(r"\x1b\[[0-9;]*m", "", Path(args.log).read_text())
train = [(int(i), float(l)) for i, l in re.findall(r"^\s*(\d+)\s+(\d+\.\d+)\s+[▼▲]", text, re.M)]
val = [(int(i), float(l)) for i, l in re.findall(r"^\s*(\d+)\s+val\s+(\d+\.\d+)", text, re.M)]

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(*zip(*train), color="#1f77b4", lw=1.6, label="Train loss")
ax.plot(*zip(*val), "o--", color="#d62728", ms=6, lw=1, label="Validation loss")
ax.set(xlabel="Iteration", ylabel="Loss", title=args.title)
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(args.out, dpi=200)
fig.savefig(Path(args.out).with_suffix(".pdf"))
print(f"train points={len(train)} val points={len(val)} -> {args.out}")
