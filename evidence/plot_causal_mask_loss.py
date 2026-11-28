import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save the plot without opening a window.
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
PATTERN = re.compile(r"^step\s+(\d+)\s*\|\s*train_loss\s+(\S+)")


def read_training_loss(filename):
    path = ROOT / "logs" / filename
    steps, losses = [], []

    for line in path.read_text().splitlines():
        match = PATTERN.match(line)
        if match:
            steps.append(int(match[1]))
            losses.append(float(match[2]))

    if not steps:
        raise ValueError(f"No train_loss entries found in {path}")

    return steps, losses


before = read_training_loss("train_log.txt")
after = read_training_loss("causal_mask_v1_train.txt")

fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

for ax in axes:
    ax.plot(*before, label="Before: local attention can see future tokens",
            color="#b45309", linewidth=2)
    ax.plot(*after, label="After: causal local attention",
            color="#1d4ed8", linewidth=2)
    ax.set_ylabel("Training loss")
    ax.grid(alpha=0.25)

axes[0].set_title("Full training run", loc="left")
axes[0].legend()
axes[1].set_title("Zoom near zero", loc="left")
axes[1].set_ylim(0, 2)
axes[1].set_xlabel("Training step")

fig.suptitle("Effect of fixing the causal attention mask", fontsize=15)
fig.tight_layout()

output = EVIDENCE / "causal_mask_training_loss.png"
fig.savefig(output, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Saved {output}")