# Changes Log

Step-by-step log of fixes applied to the Underperforming Model repository and their measured effects on `python benchmark.py` (`data/val.txt`, `checkpoints/model.pt`).

---

## Step 1: Fix Training/Inference Tokenizer Vocabulary Mismatch

### Symptom
Baseline evaluation on `checkpoints/model.pt` (`logs/tokenizer_fix_v1_before.txt`) produced near-random performance:
- `loss`: `6.9882` (perplexity `1083.750`)
- `fact acc`: `1.9%` (`44/2311`)
- `rule acc`: `0.0%` (`0/1696`)
- `agree acc`: `10.0%` (`280/2805`)

### Root Cause
`train.py` built the vocabulary using `Tokenizer.build("data/train.txt")` (sorted by descending word frequency) and saved it to `data/vocab.json`. However, `inference.py` (`load_tokenizer`) ignored `data/vocab.json` and rebuilt a different vocabulary via `Tokenizer.from_corpus("data/train.txt")` (sorted alphabetically).

Although both vocabularies had 73 tokens, almost every word was mapped to a different ID (for example, `ask` had ID `8` during training/in `data/vocab.json`, whereas `Tokenizer.from_corpus` assigned `ask` ID `7`, which corresponded to `ka` in the trained embedding table). As a result, `inference.py` and `benchmark.py` fed wrong token IDs into the model and decoded predictions through the wrong `itos` mapping.

### Fix Applied
In `inference.py` (`load_tokenizer`, lines 10–11):
- **Before:**
  ```python
  def load_tokenizer(data_dir="data"):
      return Tokenizer.from_corpus(os.path.join(data_dir, "train.txt"))
  ```
- **After:**
  ```python
  def load_tokenizer(data_dir="data"):
      return Tokenizer.from_json(os.path.join(data_dir, "vocab.json"))
  ```

### Measured Result
Comparing `logs/tokenizer_fix_v1_before.txt` vs `logs/tokenizer_fix_v1_after.txt` (without retraining):

| Metric | Before | After |
|---|---|---|
| Loss | `6.9882` | `0.1546` |
| Perplexity | `1083.750` | `1.167` |
| `fact acc` | `1.9%` (`44/2311`) | `66.2%` (`1530/2311`) |
| `rule acc` | `0.0%` (`0/1696`) | `10.2%` (`173/1696`) |
| `agree acc` | `10.0%` (`280/2805`) | `21.0%` (`589/2805`) |

---

## Step 2: Set Model to Evaluation Mode (`model.eval()`) in `inference.py`

### Symptom
After fixing the tokenizer in Step 1, repeated benchmark runs produced different scores on the same checkpoint (`logs/tokenizer_fix_v1_after.txt` vs `logs/dropout_v1_before.txt`), and accuracy/speed were degraded:
- `logs/tokenizer_fix_v1_after.txt`: `loss 0.1546`, `fact 66.2%`, `rule 10.2%`, `agree 21.0%` (`11s`)
- `logs/dropout_v1_before.txt`: `loss 0.1597`, `fact 64.5%`, `rule 9.4%`, `agree 22.9%` (`10s`)

### Root Cause
`inference.load_model` instantiated `GPT(cfg)` (which defaults to training mode `self.training == True`) and loaded the checkpoint weights without calling `model.eval()`. As a result, `nn.Dropout(0.1)` in `GPT.tok_emb`, `Block`, and `Attention` (`F.scaled_dot_product_attention(..., dropout_p=self.dropout if self.training else 0.0)`) remained active during both `inference.py` and `benchmark.py`, randomly dropping activations/attention weights and making evaluation non-deterministic.

### Fix Applied
In `inference.py` (`load_model`, lines 14–23):
- **Before:**
  ```python
      model = GPT(cfg)
      model.load_state_dict(ck["model"])
      return model
  ```
- **After:**
  ```python
      model = GPT(cfg)
      model.load_state_dict(ck["model"])
      model.eval()
      return model
  ```

### Measured Result
Comparing `logs/dropout_v1_before.txt` vs `logs/dropout_v1_after.txt` and `logs/dropout_v1_after_repeating_to_check.txt`:

| Metric | Before (`dropout_v1_before.txt`) | After (`dropout_v1_after.txt`) | Repeat Check (`dropout_v1_after_repeating_to_check.txt`) |
|---|---|---|---|
| Loss | `0.1597` | `0.1604` | `0.1604` |
| Perplexity | `1.173` | `1.174` | `1.174` |
| `fact acc` | `64.5%` (`1491/2311`) | `68.7%` (`1587/2311`) | `68.7%` (`1587/2311`) |
| `rule acc` | `9.4%` (`160/1696`) | `15.2%` (`257/1696`) | `15.2%` (`257/1696`) |
| `agree acc` | `22.9%` (`643/2805`) | `23.3%` (`654/2805`) | `23.3%` (`654/2805`) |
| Runtime | `10s` | `4s` | `4s` |

Results are now 100% deterministic across repeated runs, and `fact`/`rule`/`agree` accuracies improved (alongside faster execution without dropout overhead).

---

## Step 3: Pass `rope_base` from Checkpoint Config in `inference.py`

### Symptom
Even with the right vocabulary and `model.eval()`, evaluation scores remained artificially depressed (`logs/rope_base_v1_before.txt`):
- `loss`: `0.1604` (perplexity `1.174`)
- `fact acc`: `68.7%` (`1587/2311`)
- `rule acc`: `15.2%` (`257/1696`)
- `agree acc`: `23.3%` (`654/2805`)

### Root Cause
`train.py` trains the model with `rope_base=10000.0` (saved in `ck["config"]["rope_base"]`), whereas `GPTConfig` in `model.py` defines a default of `rope_base: float = 500.0`. Because `inference.load_model` did not forward `rope_base` when reconstructing `GPTConfig`, all RoPE inverse frequencies (`1.0 / (base ** ...)`) at inference and benchmark time were computed with `500.0` instead of `10000.0`, distorting relative positional rotations for every token position > 0.

### Fix Applied
In `inference.py` (`load_model`, lines 17–20):
- **Before:**
  ```python
      cfg = GPTConfig(vocab_size=c["vocab_size"], block_size=c["block_size"], n_layer=c["n_layer"],
                      n_head=c["n_head"], n_embd=c["n_embd"], window=c["window"],
                      local_layers=tuple(c["local_layers"]), dropout=c["dropout"])
  ```
- **After:**
  ```python
      cfg = GPTConfig(vocab_size=c["vocab_size"], block_size=c["block_size"], n_layer=c["n_layer"],
                      n_head=c["n_head"], n_embd=c["n_embd"], window=c["window"],
                      local_layers=tuple(c["local_layers"]), dropout=c["dropout"],
                      rope_base=c["rope_base"])
  ```

### Measured Result
Comparing `logs/rope_base_v1_before.txt` vs `logs/rope_base_v1_after.txt` (without retraining):

| Metric | Before (`rope_base=500.0`) | After (`rope_base=10000.0`) |
|---|---|---|
| Loss | `0.1604` | `0.1502` |
| Perplexity | `1.174` | `1.162` |
| `fact acc` | `68.7%` (`1587/2311`) | `73.0%` (`1686/2311`) |
| `rule acc` | `15.2%` (`257/1696`) | `23.1%` (`391/1696`) |
| `agree acc` | `23.3%` (`654/2805`) | `37.1%` (`1040/2805`) |
| Runtime | `4s` | `4s` |

---

## Step 4: Fix Non-Causal Local Attention Mask in `model.py` and Retrain

### Symptom
1. During the original training run (`logs/train_log.txt`), `val_loss` collapsed unrealistically to `0.0000` by step 200, even though Veltrian contains genuinely unpredictable tokens (e.g., random nouns, verb stems, and segment transitions).
2. Even after fixing all inference-time issues in `inference.py` (Steps 1–3), the shipped checkpoint `checkpoints/model.pt` achieved low teacher-forced loss (`0.1502`) when given full documents, yet failed on prefix-only next-token prediction (`fact 73.0%`, `rule 23.1%`, `agree 37.1%` in `logs/rope_base_v1_after.txt`).

### Root Cause
In `model.py` (`build_mask`, lines 27–36), `local_layers=(1, 3)` used `window=16`, which hit the branch:
```python
local = (i - j).abs() < window
return local
```
Because `local` was returned without `& causal`, every position `i` in layers 1 and 3 could attend to up to `window - 1 = 15` **future** tokens (`j > i`). A mask check on row `1` (`logs/causal_mask_v1_before.txt`) confirmed `[True, True, True, True]` instead of `[True, True, False, False]`.

During parallel teacher-forced training and validation, the model bypassed learning Veltrian by peeking at `x[t+1] = y[t]` through layers 1 and 3. At autoregressive/prefix-only evaluation (`benchmark.py`, `inference.py`), future tokens do not exist, causing accuracy to drop sharply. Because this corrupted the learned weights, a retrain was required after fixing the mask.

### Fix Applied
1. In `model.py` (`build_mask`, line 36):
   - **Before:**
     ```python
     return local
     ```
   - **After:**
     ```python
     return local & causal
     ```
   - Verified mask check (`logs/causal_mask_v1_after.txt`): `[True, True, False, False]`.
2. Retrained for 1,000 steps (`checkpoints/causal_mask_v1.pt`, logged in `logs/causal_mask_v1_train.txt`):
   - `val_loss` converged smoothly to `0.8449` at step 1000 (`195.4s` elapsed) instead of collapsing to `0.0000`.

### Measured Result
Comparing `logs/rope_base_v1_after.txt` (`checkpoints/model.pt`, trained with leaky mask) vs `logs/causal_mask_v1_benchmark.txt` (`checkpoints/causal_mask_v1.pt`, retrained with causal local mask):

| Metric | Before (`checkpoints/model.pt`) | After (`checkpoints/causal_mask_v1.pt`) |
|---|---|---|
| Loss | `0.1502` | `1.1506` |
| Perplexity | `1.162` | `3.160` |
| `fact acc` | `73.0%` (`1686/2311`) | `100.0%` (`2311/2311`) |
| `rule acc` | `23.1%` (`391/1696`) | `100.0%` (`1696/1696`) |
| `agree acc` | `37.1%` (`1040/2805`) | `100.0%` (`2805/2805`) |
| Runtime | `4s` | `4s` |

Teacher-forced loss is higher (`1.1506` vs `0.1502`) because the model can no longer cheat by reading future tokens, while all three deterministic/grammatical prefix-only tasks jump to **100.0%**.




