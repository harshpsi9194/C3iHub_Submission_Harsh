"""Train the Veltrian language model.

    python train.py                       # ~10-15 min on a laptop CPU with defaults
    python train.py --steps 200           # quick smoke test
"""
import argparse, math, os, time
from dataclasses import asdict

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig
from tokenizer import Tokenizer

# Model configuration used for the shipped checkpoint
CONFIG = dict(block_size=120, n_layer=4, n_head=4, n_embd=96, window=16,
              local_layers=(1, 3), dropout=0.1, rope_base=10000.0)


def load_docs(path, tok, block_size):
    rows = []
    for line in open(path):
        ids = tok.encode(line)[:block_size]
        rows.append(ids + [tok.pad_id] * (block_size - len(ids)))     # right-pad to block_size
    return torch.tensor(rows, dtype=torch.long)


def lr_at(step, total, base_lr, warmup=100):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(model, data, bs=64, pad_id=0):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(data), bs):
        b = data[i:i + bs]
        x, y = b[:, :-1], b[:, 1:]
        logits = model(x)
        tot += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1),
            ignore_index=pad_id, reduction="sum",
        ).item()
        n += (y != pad_id).sum().item()
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="checkpoints/model.pt")
    ap.add_argument("--log", default="logs/train_log.txt")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    tok = Tokenizer.build(os.path.join(a.data_dir, "train.txt"))
    tok.save(os.path.join(a.data_dir, "vocab.json"))
    train = load_docs(os.path.join(a.data_dir, "train.txt"), tok, CONFIG["block_size"])
    val = load_docs(os.path.join(a.data_dir, "val.txt"), tok, CONFIG["block_size"])

    cfg = GPTConfig(vocab_size=len(tok), **CONFIG)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M  vocab: {len(tok)}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    logf = open(a.log, "w")
    t0 = time.time()
    model.train()
    for step in range(a.steps + 1):
        lr = lr_at(step, a.steps, a.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        if step % 100 == 0:
            vl = evaluate(model, val, pad_id=tok.pad_id)
            msg = f"step {step:5d} | lr {lr:.2e} | val_loss {vl:.4f} | elapsed {time.time()-t0:6.1f}s"
            print(msg); logf.write(msg + "\n"); logf.flush()
        if step == a.steps:
            break
        b = train[torch.randint(len(train), (a.batch,))]
        x, y = b[:, :-1], b[:, 1:]
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=tok.pad_id)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 20 == 0:
            msg = f"step {step:5d} | train_loss {loss.item():.4f}"
            logf.write(msg + "\n")
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": a.steps}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
