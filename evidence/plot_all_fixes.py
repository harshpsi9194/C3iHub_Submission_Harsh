import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
OUTPUT = ROOT / "evidence" / "all_fixes.png"

# One benchmark per distinct model/code configuration, in experiment order.
stages = [
    ("Original", "tokenizer_fix_v1_before.txt"),
    ("Tokenizer\nfixed", "tokenizer_fix_v1_after.txt"),
    ("Dropout\ndisabled", "dropout_v1_after.txt"),
    ("RoPE base\nrestored", "rope_base_v1_after.txt"),
    ("Causal mask\n+ retraining", "causal_mask_v1_benchmark.txt"),
]

padding_log = "causal_mask_ignore_pad_v1_benchmark.txt"
if (LOGS / padding_log).is_file():
    stages.append(("Ignore padding\n+ retraining", padding_log))
else:
    print(f"Padding stage pending: {padding_log}")

loss_pattern = re.compile(r"^\s*loss\s*:\s*([\d.]+)", re.MULTILINE)
accuracy_pattern = re.compile(
    r"^\s*(fact|rule|agree)\s+acc\s*:\s*[\d.]+%\s*"
    r"\((\d+)/(\d+)\)",
    re.MULTILINE,
)


def read_benchmark(filename):
    text = (LOGS / filename).read_text()
    loss_match = loss_pattern.search(text)
    accuracy = {
        name: 100 * int(correct) / int(total)
        for name, correct, total in accuracy_pattern.findall(text)
    }
    if loss_match is None or set(accuracy) != {"fact", "rule", "agree"}:
        raise ValueError(f"Incomplete benchmark output in {filename}")
    return float(loss_match[1]), accuracy


results = [read_benchmark(filename) for _, filename in stages]
labels = [label for label, _ in stages]
positions = list(range(len(stages)))

fig, (ax_acc, ax_loss) = plt.subplots(
    2, 1, figsize=(11, 7.5), sharex=True,
    gridspec_kw={"height_ratios": [1.35, 1]},
)

# Grouped bars keep all three metrics visible even when each reaches 100%.
metrics = [
    ("fact", "Fact", "#2468a2"),
    ("rule", "Rule", "#c46b13"),
    ("agree", "Verb agreement", "#278260"),
]
width = 0.24

for offset, (key, label, color) in zip((-1, 0, 1), metrics):
    ax_acc.bar(
        [x + offset * width for x in positions],
        [accuracy[key] for _, accuracy in results],
        width=width, label=label, color=color,
    )

ax_acc.set_ylabel("Validation accuracy (%)")
ax_acc.set_ylim(0, 108)
ax_acc.set_yticks(range(0, 101, 20))
ax_acc.legend(loc="upper left", ncol=3)

# A log scale keeps both the original loss (~7) and the inference fixes (~0.15)
# readable. Labels give the actual benchmark losses.
losses = [loss for loss, _ in results]
ax_loss.scatter(positions, losses, color="#67469b", s=55, zorder=3)
ax_loss.set_yscale("log")
ax_loss.set_ylim(min(losses) / 1.6, max(losses) * 2)
ax_loss.set_ylabel("Validation loss (log scale)")

for x, loss in zip(positions, losses):
    ax_loss.annotate(
        f"{loss:.4f}", (x, loss), xytext=(0, 8),
        textcoords="offset points", ha="center", fontsize=9,
    )

for ax in (ax_acc, ax_loss):
    ax.axvline(3.5, color="#555555", linestyle="--", linewidth=1.2)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

ax_loss.set_xticks(positions, labels)
fig.suptitle("Validation performance after each fix", fontsize=15)
fig.text(
    0.5, 0.025,
    "Dashed line: retraining begins. Earlier checkpoints used a mask that "
    "allowed future tokens during loss evaluation.",
    ha="center", fontsize=9,
)
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
fig.savefig(OUTPUT, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\n{'Stage':<28} {'Loss':>8} {'Fact':>8} {'Rule':>8} {'Agree':>8}")
for (label, _), (loss, accuracy) in zip(stages, results):
    name = label.replace("\n", " ")
    print(
        f"{name:<28} {loss:>8.4f} {accuracy['fact']:>7.1f}% "
        f"{accuracy['rule']:>7.1f}% {accuracy['agree']:>7.1f}%"
    )

print(f"\nSaved {OUTPUT}")