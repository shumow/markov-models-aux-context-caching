# Tutorial — Running the Markov Cache Code

This walks you from zero to reproducing the stage-1 results, reading the output, changing the
knobs, and feeding in your own sequences.

---

## 1. Prerequisites

You need Python 3.9+ and two packages:

```bash
python3 -m pip install numpy matplotlib
```

That's it — the code uses only `numpy`, `matplotlib`, and the standard library.

**Files you should have:**

| File | What it is |
|---|---|
| `markov_cache.py` | The reusable core library (models, combiners, evaluator, synthetic source) |
| `demo_stage1.py` | The driver that runs the three experiments and saves the figure |
| `results/stage1_results.png` | The output figure (regenerated when you run the demo) |

Keep `markov_cache.py` and `demo_stage1.py` in the same folder.

---

## 2. Quick start

From the folder containing both files:

```bash
python3 demo_stage1.py
```

It prints three blocks of results to the terminal and writes `results/stage1_results.png`.
Runtime is a few seconds.

### 2.1 The interactive demo

Prefer to turn the knobs by hand? Install Streamlit (`pip install streamlit`, or it comes with
`requirements.txt`) and run:

```bash
streamlit run gui_app.py
```

It opens in your browser with sidebar knobs (`V`, orders, `pi_ctx`, `doc_len`, combination method,
`λ`/`a`, …) and a live `L/V` regime indicator, plus three tabs: the **warm-up curve** (bits/symbol
and reliance vs. position), a **streaming view** that steps a single document symbol-by-symbol
showing the global/cache/combined distributions and a "reliance on context" gauge, and on-demand
**sweeps**. Drag `pi_ctx` to 0, or push `V` up and `doc_len` down, and watch the cache stop helping.

---

## 3. What you should see

### 3.1 Terminal output (numbers may vary slightly by NumPy version)

```
Building corpus and training the global model...
  uniform baseline = 3.585 bits/symbol  (V=12)

=== Experiment 1: overall bits/symbol and the cache 'warm-up' curve ===
  global only                               :  3.536 bits/symbol
  global + cache (linear, lam=0.40)         :  2.493 bits/symbol
  global + cache (dirichlet, a=1.0)         :  2.481 bits/symbol

  bits/symbol by position in document (cache warms up as context fills):
  position bucket:      1      2      3      4      5      6      7      8
  global only           3.54   3.53   3.54   3.54   3.54   3.54   3.54   3.53
  global + cache (lin)  2.97   2.55   2.45   2.43   2.39   2.39   2.37   2.37
  global + cache (dir)  3.02   2.62   2.47   2.43   2.36   2.34   2.30   2.30

=== Experiment 2: cache gain vs. burstiness (pi_ctx) ===
   0.0  | global 2.868 | +cache 3.365 | gain -0.497
   ...
   0.8  | global 3.540 | +cache 2.483 | gain  1.057

=== Experiment 3: cache gain vs. cache order (source is order-1) ===
      0       |  3.410  |  +0.126
      1       |  2.481  |  +1.055   <- sweet spot
      2       |  2.821  |  +0.716
      3       |  3.115  |  +0.421

Saved figure -> results/stage1_results.png
```

### 3.2 How to read the figure

`stage1_results.png` has three panels:

1. **Cache warm-up (left).** Bits/symbol vs. position in the document. The flat top line is
   global-only — it cannot adapt within a sequence. The two descending lines are the cache models
   getting better as the context fills. *This panel is the in-context-learning analogy in one
   picture.*
2. **Gain tracks burstiness (middle).** Bits saved by the cache vs. `pi_ctx` (how much
   document-specific structure exists). It rises with structure and dips **below zero** when there
   is nothing local to learn — the cache has a cost when it's not needed.
3. **Order matters (right).** Bits saved vs. cache order. The source is order-1, so order-1 wins;
   order-0 misses the transition structure and orders 2–3 fragment the data. This sets up why a
   *fixed* order is a compromise (and why stage 2 uses a variable order).

---

## 4. Turning the knobs

All the experiment settings live in a single config block at the top of `demo_stage1.py`:

```python
V        = 12     # vocabulary size
ORDER    = 1      # order of BOTH the global model and the default cache
CONC_G   = 0.5    # global transitions: lower = peakier (more predictable)
CONC_D   = 0.1    # per-document transitions: lower = peakier
PI_CTX   = 0.8    # fraction of steps drawn from document-specific rules (burstiness dial)
N_TRAIN  = 3000   # number of training documents
N_TEST   = 500    # number of test documents
DOC_LEN  = 500    # symbols per document
LAM      = 0.4    # linear-interpolation weight on the GLOBAL model
DIR_A    = 1.0    # Dirichlet prior strength (pseudo-counts of the global prior)
```

Things worth trying:

- **`PI_CTX = 0.0`** — kill all local structure. The cache should now *hurt* (negative gain): proof
  that a cache is only worth its cost when there's something to adapt to.
- **`DOC_LEN = 80`** with **`V = 60`** — push into the sparse regime. Each order-1 context is now
  seen only ~1–2 times per document, so the cache becomes mostly noise and its gain collapses or goes
  negative. *This is the failure mode that stage 2 (PPM) is built to fix*, so it's worth seeing.
- **`LAM` / `DIR_A`** — watch how trusting the cache more or less moves the warm-up curve. Very low
  `DIR_A` lets the cache take over fast (good once warm, risky when cold).

> **Rule of thumb:** the fixed-order cache only works when each context repeats enough to estimate.
> With `V` symbols and documents of length `L`, an order-1 context is seen about `L / V` times — keep
> that comfortably above ~10 for a clean result.

---

## 5. Using the library directly

You don't have to go through the demo. The core API is small.

### 5.1 Train a global model and evaluate

```python
import numpy as np
from markov_cache import (
    peaky_transition_matrix, make_corpus, MarkovCounts, evaluate,
)

rng = np.random.default_rng(0)
V = 12

# 1. Build a synthetic source and a corpus.
G = peaky_transition_matrix(V, concentration=0.5, rng=rng)
train = make_corpus(G, pi_ctx=0.8, n_docs=3000, doc_len=500, concentration=0.1, rng=rng)
test  = make_corpus(G, pi_ctx=0.8, n_docs=500,  doc_len=500, concentration=0.1, rng=rng)

# 2. Fit the frozen global model.
global_model = MarkovCounts(order=1, V=V).fit(train)

# 3. Evaluate three ways. Returns (overall_bits_per_symbol, per_position_curve).
g,   _ = evaluate(test, global_model, cache_order=1, method="global",    weight=None)
lin, _ = evaluate(test, global_model, cache_order=1, method="linear",    weight=0.4)
dir_, _ = evaluate(test, global_model, cache_order=1, method="dirichlet", weight=1.0)

print(f"global={g:.3f}  linear={lin:.3f}  dirichlet={dir_:.3f}  bits/symbol")
```

### 5.2 The pieces

- `MarkovCounts(order, V)` — a count table. `.fit(list_of_sequences)` for the global model;
  `.observe(history, symbol)` to update a live cache; `.raw_counts(history)` to look up a context.
- `global_dist(model, history, alpha=0.1)` — smoothed global predictive distribution (a length-`V`
  NumPy array).
- `combine_linear(pg, cache, history, lam)` and `combine_dirichlet(pg, cache, history, a)` — the two
  ways to merge the global distribution `pg` with the cache.
- `evaluate(test_docs, global_model, *, cache_order, method, weight, g_alpha=0.1, n_buckets=8)` —
  prequential bits/symbol. `method` is `"global"`, `"linear"`, or `"dirichlet"`; `weight` is `lam`
  (linear) or `a` (Dirichlet).

### 5.3 Generating text and suggesting the next token

The same models can *generate*, not just score. The caller picks the **approach**; the original
Markov code is reused, never replaced.

```python
from markov_cache import BackoffModel, make_predictor, generate, suggest
from text_adapter import encode_text, to_documents
import numpy as np

text = open("mybook.txt").read()
adapter, ids, _ = encode_text(text, "char")
gm = BackoffModel(4, adapter.V).fit(to_documents(ids, 1000))

# Autoregressive generation. Swap approach= to "global" / "linear" / "dirichlet".
pred = make_predictor(gm, approach="dirichlet", cache_order=4)
out = generate(pred, length=300, rng=np.random.default_rng(0),
               prompt=adapter.encode(list("It is a truth ")))
print("".join(adapter.decode(out)))

# Predictive text: top-k next symbols (e.g. word-level for next-word suggestions).
for sym, p in suggest(make_predictor(gm, approach="global"), adapter.encode(list("It is ")), k=5):
    print(adapter.itos[sym], round(p, 3))
```

`make_predictor(...)` returns an object with `.dist(history)` / `.observe(history, symbol)` /
`.reset()`; `generate` streams symbols prequentially (score-then-observe), `suggest` is read-only.
See `demo_generate.py` for a full run. (PPM, dev-plan item 2.6, will be selectable as
`approach="ppm"` with no other code change.)

---

## 6. Feeding in your own sequences

The library only ever sees lists of integers, so any data works once you map it to integer ids.

> **Already wired up:** `text_adapter.py` provides exactly this mapping (`encode_text`,
> `to_documents`, char/word tokenizers), and `demo_stage2_realtext.py` runs the full real-text
> regime map on a Project Gutenberg book — see [04_realtext_results.md](04_realtext_results.md).
> The examples below show the same idea by hand if you want to roll your own.

### 6.1 Character-level, from a string

```python
text = open("mybook.txt").read()

# Map characters -> ids.
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)

ids = [stoi[c] for c in text]

# Split into "documents" (e.g., 500-char chunks) so the cache resets per chunk.
docs = [ids[i:i + 500] for i in range(0, len(ids), 500)]

# Hold out the last 10% for testing.
cut = int(0.9 * len(docs))
train_docs, test_docs = docs[:cut], docs[cut:]

from markov_cache import MarkovCounts, evaluate
gm = MarkovCounts(order=2, V=V).fit(train_docs)   # order-2 (trigram) on characters
g,   _ = evaluate(test_docs, gm, cache_order=2, method="global",    weight=None)
dir_, _ = evaluate(test_docs, gm, cache_order=2, method="dirichlet", weight=1.0)
print(f"char-level: global={g:.3f}  +cache={dir_:.3f}  bits/symbol")
```

### 6.2 Word-level

Same idea, but tokenize into words and build the vocabulary from unique words. Be aware: word
vocabularies are large, so order-1 word contexts are sparse and the *unigram* cache (`cache_order=0`)
may do most of the work — exactly the historical cache-model finding, and a good motivator for the
variable-order predictor coming in stage 2.

```python
import re
words = re.findall(r"\w+|[^\w\s]", text.lower())
vocab = sorted(set(words))
stoi = {w: i for i, w in enumerate(vocab)}
ids = [stoi[w] for w in words]
# ... chunk, split, fit, evaluate as above ...
```

---

## 7. Troubleshooting

- **"The cache makes things worse."** Usually expected, not a bug. Either there's no local structure
  to learn (`pi_ctx` near 0), or you're in the sparse regime (large `V`, short documents) where the
  cache can't get enough samples per context. Check `L / V` — if it's small, that's your answer.
- **`bits/symbol` near `log2(V)` everywhere.** The model is basically guessing uniformly — likely an
  unseen-context fallback firing constantly. Increase training data, lower the order, or check your
  id-mapping.
- **Probabilities don't sum to 1 / NaNs.** Make sure you're using `global_dist` (which smooths) rather
  than raw counts, and that `alpha`/`a` are strictly positive.
- **Different numbers than this tutorial.** Small differences across NumPy versions or seeds are
  normal; the *qualitative* pattern (flat global line, descending cache line, gain rising with
  `pi_ctx`, order-1 winning) should always hold.
