"""Benchmark a checkpoint on a Veltrian split.

    python benchmark.py                          # data/val.txt with checkpoints/model.pt
    python benchmark.py --ckpt other.pt --split val

Reports
  * teacher-forced loss / perplexity over all real (non-pad) tokens
  * fact accuracy    : given "... ask NAME" the model must output the NAME's value
  * rule accuracy    : given "... map nX ->" the model must output the mapped number
  * agree accuracy   : given "ART SUBJ" the model must produce a verb of the correct form
Query accuracy is measured from the PREFIX ONLY (greedy next-token prediction), exactly
as the model would be used in practice.
"""
import argparse, os, sys, time
from collections import defaultdict

import torch
import torch.nn.functional as F

import inference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/model.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-docs", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()

    tok = inference.load_tokenizer(a.data_dir)
    model = inference.load_model(a.ckpt)
    lines = [l for l in open(os.path.join(a.data_dir, a.split + ".txt")) if l.strip()]
    if a.max_docs:
        lines = lines[: a.max_docs]

    # ---- 1. teacher-forced loss over real tokens ---------------------------------------
    tot, n = 0.0, 0
    with torch.no_grad():
        for line in lines:
            ids = torch.tensor([tok.encode(line)])
            logits = model(ids[:, :-1])
            tot += F.cross_entropy(logits[0], ids[0, 1:], reduction="sum").item()
            n += ids.size(1) - 1
    loss = tot / n

    # ---- 2. query accuracy from prefixes ----------------------------------------------
    # verbs seen in this split (token that follows "ART NOUN" at the start of a sentence)
    verbs = set()
    for line in lines:
        w_ = line.split()
        for w in range(2, len(w_)):
            if w_[w - 2] in ("ka", "mu") and (w < 3 or w_[w - 3] in (".", ";")):
                verbs.add(w_[w])
    by_len = defaultdict(list)       # prefix length -> [(prefix_ids, expected_id, kind)]
    for line in lines:
        words = line.split()
        ids = tok.encode(line)
        for t in range(1, len(words) + 1):         # ids index t  <->  words index t-1
            w = t - 1
            if w >= 2 and words[w - 2] == "ask":
                kind = "fact"
            elif w >= 3 and words[w - 1] == "->" and words[w - 3] == "map":
                kind = "rule"
            elif w >= 2 and words[w - 2] in ("ka", "mu") and (w < 3 or words[w - 3] in (".", ";")):
                kind = "agree"
            else:
                continue
            by_len[t].append((ids[:t], ids[t], kind))
    stats = defaultdict(lambda: [0, 0])
    with torch.no_grad():
        for t, items in by_len.items():
            x = torch.tensor([it[0] for it in items])
            pred = model(x)[:, -1].argmax(-1).tolist()
            for it, p in zip(items, pred):
                kind = it[2]
                if kind == "agree":      # verb stem is random; check the predicted word is a verb of the RIGHT FORM
                    pw, ew = tok.itos[p], tok.itos[it[1]]
                    ok = int(pw in verbs and pw[-1] == ew[-1])
                else:
                    ok = int(p == it[1])
                stats[kind][0] += ok; stats[kind][1] += 1

    print(f"checkpoint : {a.ckpt}\nsplit      : {a.split} ({len(lines)} docs)")
    print(f"loss       : {loss:.4f}   (perplexity {torch.exp(torch.tensor(loss)).item():.3f})")
    for k in ["fact", "rule", "agree"]:
        c, m = stats[k]
        print(f"{k:<8} acc : {c/max(m,1):6.1%}   ({c}/{m})")
    print(f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
