"""Helpers to load a trained checkpoint and generate text."""
import argparse, os

import torch

from model import GPT, GPTConfig
from tokenizer import Tokenizer


def load_tokenizer(data_dir="data"):
    return Tokenizer.from_json(os.path.join(data_dir, "vocab.json"))


def load_model(path="checkpoints/model.pt"):
    ck = torch.load(path, map_location="cpu")
    c = ck["config"]
    cfg = GPTConfig(vocab_size=c["vocab_size"], block_size=c["block_size"], n_layer=c["n_layer"],
                    n_head=c["n_head"], n_embd=c["n_embd"], window=c["window"],
                    local_layers=tuple(c["local_layers"]), dropout=c["dropout"], 
                    rope_base=c["rope_base"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


@torch.no_grad()
def generate(model, tok, prompt, max_new=8):
    """Greedy decoding. `prompt` is Veltrian text (no special tokens)."""
    ids = torch.tensor([tok.encode(prompt)[:-1]])           # <bos> + prompt, no <eos>
    for _ in range(max_new):
        nxt = model(ids[:, -model.cfg.block_size:])[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if nxt.item() == tok.eos_id:
            break
    return tok.decode(ids[0].tolist(), skip_special=True)


def demo(n=12, data_dir="data", ckpt="checkpoints/model.pt"):
    tok, model = load_tokenizer(data_dir), load_model(ckpt)
    docs = [l.split() for l in open(os.path.join(data_dir, "val.txt"))]
    for d in docs[:n]:
        # cut right after the first fact query name and ask the model to continue
        k = d.index("ask") + 2
        prompt, truth = " ".join(d[:k]), " ".join(d[k:k + 4])
        print(f"PROMPT (tail): ...{' '.join(d[max(0,k-6):k])}")
        print(f"  expected   : {truth}")
        print(f"  model says : {' '.join(generate(model, tok, prompt, 4).split()[k:])}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/model.pt")
    ap.add_argument("--data-dir", default="data")
    a = ap.parse_args()
    demo(data_dir=a.data_dir, ckpt=a.ckpt)
