# The Underperforming Model

Hardware: an ordinary laptop CPU is enough. No GPU or special resources are needed.

---

## 1. Background

Our team trained a small decoder-only language model on **Veltrian**, a synthetic language we
invented for this exercise. It does not exist anywhere online, so the only way to learn about
it is to work with the data and the model in this folder.

A Veltrian document (one per line in `data/*.txt`) is a stream of whitespace-separated
words made of short segments of three kinds:

* **facts** - `ask kor tal ;` (a name followed by its value)
* **rules** - `map n3 -> n4 ;` (a number mapped to another number)
* **sentences** - grammatical sentences built from Veltrian nouns, verbs and articles.

The language has fixed regularities that a model can learn from the training data (for
example, what a given name always means, how numbers map, and how verbs agree with their
subjects). A *correct* model should learn them and model the sentences well. **Ours does
not.** The checkpoint we trained and the tools we built around it have produced results
that the team does not trust, and nobody can say why. Your job is to find out.

## 2. What you are given

| Path | What it is |
|---|---|
| `data/train.txt`, `data/val.txt` | 12,000 training documents and 400 validation documents |
| `data/vocab.json` | the vocabulary written out by `train.py` |
| `model.py`, `tokenizer.py` | model and tokenizer code |
| `train.py` | the exact training script used for the shipped checkpoint |
| `inference.py` | loading and generation helpers |
| `benchmark.py` | our evaluation script (loss/perplexity plus accuracy on facts, rules and verb agreement) |
| `checkpoints/model.pt` | the shipped checkpoint (0.45M parameters) |
| `logs/train_log.txt` | the training log of that checkpoint |
| `logs/benchmark_baseline.txt` | output of `python benchmark.py` on the shipped checkpoint |
| `samples/generations.txt` | a few generations from the shipped checkpoint (`python inference.py`) |

Setup: Python 3.9+ and `pip install -r requirements.txt`. Check that
`python benchmark.py` gives numbers close to `logs/benchmark_baseline.txt` (it takes under a minute).
A full retraining run (`python train.py`, 1,000 steps) takes roughly 3-10 minutes depending
on your CPU. `python train.py --steps 100` is a quick smoke test.

## 3. Your task

1. **Diagnose.** The model underperforms for *more than one* reason. The causes are of
   different kinds and difficulty: some live in the code around the model, some in the
   model/training code itself. Find as many as you can.
2. **Prove it.** For every cause you claim, give *evidence from an experiment you ran*
   (a number, a plot, a controlled comparison), not just "this line looks wrong".
   Say how confident you are.
3. **Fix.** Repair what you can and show the measured improvement with
   `python benchmark.py`. Anything that changes the weights has to be demonstrated by a
   retrained checkpoint. You may change anything except the *definitions of the metrics* in
   `benchmark.py` and the contents of `data/val.txt`; you may keep the same model size and
   training budget (1,000 steps) or justify a change.
4. **Report.** Write `REPORT.md` (about 2-3 pages) covering for each issue:
   *symptom -> hypothesis -> experiment -> evidence -> fix*, and finish with what is
   **still unresolved or uncertain** and what you would do next with more time.

## 4. What to submit (a single zip)

```
REPORT.md                  your report
AI_USAGE.md                a short, honest declaration of any tools you used (write "None" if none)
code/                      your modified code (model.py, tokenizer.py, train.py, inference.py, ...)
evidence/                  scripts / notebooks / plots that reproduce the evidence in your report
checkpoints/final_model.pt your best fixed checkpoint
logs/                      training log of that checkpoint + benchmark output before and after
```

Your `code/` folder must work as a drop-in: we will take your code files, add our private
test split as `data/test.txt`, and run
`python benchmark.py --split test --ckpt checkpoints/final_model.pt` (with our copy of
`benchmark.py`) to confirm your numbers. Make sure `inference.load_model` and
`inference.load_tokenizer` work with **default arguments** for your final checkpoint.

## 5. Ground rules

* **The use of AI tools is not recommended.** This includes chat assistants, code
  generators and autonomous coding agents. We want to see your own reasoning, and please
  do not use such tools for this exercise. Ordinary documentation, textbooks and papers
  are fine for looking up general concepts.
* **Do not upload the task materials** (code, data, checkpoint, logs, this README) to any
  online service or tool. They are confidential.
* **Work individually.** No collaboration, and do not discuss the exercise with anyone.
* If you did use any tool beyond documentation, you must say so plainly in `AI_USAGE.md`:
  what you used it for and where. Undeclared use that comes to light later will
  disqualify the submission.
* Don't just retrain with random changes and hope: we will ask *why* each change helps.
* Be honest about what you did not figure out. A correct "I'm not sure why X" is worth
  more than a confident wrong explanation.
* Questions about setup problems (installation, a script that will not run) are welcome by
  email. We cannot answer questions that hint at the solution.

## 6. How we will read your submission

We care about, in roughly this order: the quality of your **experiments and evidence**;
the number and importance of **real problems found**; whether your **fixes measurably
help**; the **clarity and honesty** of your report; and how well you can **explain and
extend** it in the live review. A short, correct, well-evidenced report beats a long
speculative one.

Good luck.
