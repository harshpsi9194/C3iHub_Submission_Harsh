"""Word-level tokenizer for the Veltrian corpus."""
import json
from collections import Counter

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


class Tokenizer:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = (self.stoi[s] for s in SPECIALS)

    # ---- construction -------------------------------------------------
    @classmethod
    def build(cls, path):
        """Vocabulary used for TRAINING: specials, then words by descending frequency."""
        counts = Counter()
        with open(path) as f:
            for line in f:
                counts.update(line.split())
        words = [w for w, _ in counts.most_common()]
        return cls(SPECIALS + words)

    @classmethod
    def from_corpus(cls, path):
        """Convenience: (re)build a vocabulary directly from a corpus file."""
        words = set()
        with open(path) as f:
            for line in f:
                words.update(line.split())
        return cls(SPECIALS + sorted(words))

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls(json.load(f)["itos"])

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"itos": self.itos}, f, indent=0)

    # ---- use ----------------------------------------------------------
    def __len__(self):
        return len(self.itos)

    def encode(self, text, add_special=True):
        ids = [self.stoi.get(w, self.unk_id) for w in text.split()]
        return [self.bos_id] + ids + [self.eos_id] if add_special else ids

    def decode(self, ids, skip_special=False):
        toks = [self.itos[i] for i in ids]
        if skip_special:
            toks = [t for t in toks if t not in SPECIALS]
        return " ".join(toks)
