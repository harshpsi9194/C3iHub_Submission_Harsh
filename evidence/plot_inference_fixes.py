import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
EVIDENCE = ROOT / "evidence"

LOSS_PATTERN = re.compile(r"^\s*loss\s*:\s*([\d.]+)", re.MULTILINE)
ACCURACY_PATTERN = re.compile(
    r"^\s*(fact|rule|agree)\s+acc\s*:\s*([\d.]+)%\s*"
    r"\((\d+)/(\d+)\)",
    re.MULTILINE,
)


def read_log(filename):
    text = (LOGS / filename).read_text()
    loss = LOSS_PATTERN.search(text)
    scores = {
        metric: (float(percent), int(correct), int(total))
        for metric, percent, correct, total in ACCURACY_PATTERN.findall(text)
    }
    if loss is None or set(scores) != {"fact", "rule", "agree"}:
        raise ValueError(f"Missing benchmark results in {filename}")
    return float(loss[1]), scores


# Each stage uses the same shipped checkpoint and validation split.
stages = [
    ("Original", "tokenizer_fix_v1_before.txt"),
    ("Tokenizer\nfixed", "tokenizer_fix_v1_after.txt"),
    ("Dropout\ndisabled", "dropout_v1_after.txt"),
    ("RoPE base\nrestored", "rope_base_v1_after.txt"),
]
metrics = [
    ("fact", "Fact", "#1769aa"),
    ("rule", "Rule", "#d97706"),
    ("agree", "Verb agreement", "#25845a"),
]

results = [read_log(filename) for _, filename in stages]
fig, ax = plt.subplots(figsize=(9, 5))
width = 0.25

for offset, (metric, label, color) in zip((-1, 0, 1), metrics):
    x = [i + offset * width for i in range(len(stages))]
    values = [scores[metric][0] for _, scores in results]
    bars = ax.bar(x, values, width, label=label, color=color)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)

ax.set_xticks(range(len(stages)), [label for label, _ in stages])
ax.set_ylabel("Validation accuracy (%)")
ax.set_ylim(0, 100)
ax.set_title("Effect of successive inference fixes")
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
fig.text(
    0.5, 0.02,
    "Same checkpoint and 400 validation documents. "
    "Dropout was active in the first two stages.",
    ha="center", fontsize=9,
)
fig.tight_layout(rect=(0, 0.06, 1, 1))

chart_path = EVIDENCE / "inference_fixes_accuracy.png"
fig.savefig(chart_path, dpi=200, bbox_inches="tight")
plt.close(fig)

# The tokenizer was already fixed in all four runs below.
runs = [
    ("Active", "tokenizer_fix_v1_after.txt"),
    ("Active", "dropout_v1_before.txt"),
    ("Disabled", "dropout_v1_after.txt"),
    ("Disabled", "dropout_v1_after_repeating_to_check.txt"),
]

rows = [
    "# Dropout repeatability on the validation set",
    "",
    "All four runs used the same checkpoint, fixed tokenizer, and RoPE base of 500.",
    "",
    "| Dropout | Source log | Loss | Fact | Rule | Verb agreement |",
    "|---|---|---:|---:|---:|---:|",
]

for mode, filename in runs:
    loss, scores = read_log(filename)
    cells = []
    for metric, _, _ in metrics:
        percent, correct, total = scores[metric]
        cells.append(f"{percent:.1f}% ({correct}/{total})")
    rows.append(
        f"| {mode} | `{filename}` | {loss:.4f} | "
        + " | ".join(cells) + " |"
    )

table_path = EVIDENCE / "dropout_repeatability.md"
table_path.write_text("\n".join(rows) + "\n")

print(f"Saved {chart_path}")
print(f"Saved {table_path}")