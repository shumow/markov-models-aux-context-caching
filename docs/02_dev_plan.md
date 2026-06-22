# Development Plan — Markov Cache / Context-Window Toy

**Project goal.** Build a minimal, fully-instrumented model of the "parametric memory vs. context
memory" split that LLMs exhibit, using a fixed **global** Markov model augmented by an online
**cache** Markov model. The artifact is pedagogical: every claim about context should be a
measured number, and each stage should expose the limitation that motivates the next.

**Status legend:** ✅ done · 🔜 next · ⬜ planned

---

## 0. Architecture overview

```
markov_cache.py        # reusable, text-agnostic core library
  ├─ synthetic source     peaky_transition_matrix, sample_document, make_corpus
  ├─ MarkovCounts         order-k count table; serves as BOTH global model and cache
  ├─ predictive dists     global_dist (add-alpha), combine_linear, combine_dirichlet
  └─ evaluate             prequential bits/symbol, overall + per-position buckets

demo_stage1.py         # driver: 3 experiments + figure
stage1_results.png     # warm-up curve, burstiness sweep, order sweep
```

Design invariants to preserve across all future work:

- The **core library stays text-agnostic** — it operates on sequences of integer symbols, so any
  tokenizer can feed it. Do not bake the synthetic generator into the model classes.
- **Prequential evaluation only** — the cache must never see a symbol before that symbol has been
  scored. This is the property that makes the LLM analogy honest.
- **One class for both roles** — `MarkovCounts` is used for the frozen global model and the live
  cache. Keep it that way; it makes the "same machinery, different data" point on its own.

---

## 1. Completed work ✅

### 1.1 ✅ Synthetic data generator
Two-layer source: a shared global transition matrix `G`, plus a fresh per-document matrix `D`
mixed in with probability `pi_ctx`. Because each `D` is independent, it averages away over the
corpus, so the global model can only learn `G` and the cache's gain is provably the in-context-only
information. `pi_ctx` is the burstiness dial.
**Acceptance (met):** at `pi_ctx = 0` the cache yields ~0 (or negative) gain; gain rises monotonically
with `pi_ctx`.

### 1.2 ✅ `MarkovCounts` model
Order-`k` count table over a `V`-symbol vocabulary, with `BOS` left-padding for short histories.
`fit()` for the global model; `observe()` for streaming cache updates; `raw_counts()` for lookups.
**Acceptance (met):** global model trained on the corpus recovers `G` up to smoothing noise.

### 1.3 ✅ Predictive distributions
`global_dist()` implements add-$\alpha$ smoothing backing off to uniform on unseen contexts.
**Acceptance (met):** returns a valid distribution (sums to 1, strictly positive) for every context.

### 1.4 ✅ Combination rules
Two combiners: `combine_linear` (classic fixed-$\lambda$ interpolation) and `combine_dirichlet`
(global model as Bayesian prior; cache weight grows automatically with evidence).
**Acceptance (met):** both reduce to the global model when the cache is empty; Dirichlet weight on
the prior equals $a/(n+a)$.

### 1.5 ✅ Prequential evaluator
`evaluate()` returns overall bits/symbol and a per-position-bucket curve, scoring before updating
the cache.
**Acceptance (met):** global-only curve is flat across position; cache curves decrease.

### 1.6 ✅ Stage-1 demo + figure
Three experiments — warm-up curve, burstiness sweep, cache-order sweep — with a 3-panel figure.
**Acceptance (met):** reproduces the documented numbers (global 3.54 → cache ~2.48 bits/symbol;
order-1 cache is the sweet spot; gain tracks `pi_ctx`).

---

## 2. Remaining work

> Ordering note: per project direction, **stress-testing on real tokenized text is the immediate
> next item**, and the **PPM / induction predictor is the final item**. The items in between are
> the minimum scaffolding real text forces on us before PPM is worth building.

### 2.1 🔜 Stress-test on real tokenized text  *(NEXT)*

**Why now.** Stage 1 lives in a friendly regime (small `V`, long documents, strong local structure).
Real text is the opposite: large vocabulary, sparse repetition, weaker and messier local structure.
We need to know how much of the stage-1 story survives contact with reality before adding complexity.

**Tasks**
- Choose a tokenization and a corpus. Start with **character-level** (small `V`, contexts repeat —
  most likely to show a clean cache gain), then **word-level** or subword (large `V`, the hard case).
  Use a public-domain text (e.g., a Project Gutenberg book) split into "documents" (chapters/pages).
- Add a thin **adapter** mapping tokens → integer ids and back; keep the core library untouched.
- Re-run all three stage-1 experiments on real text and record bits/symbol vs. the global baseline.
- **Re-run in the harsh regime that broke the cache during stage-1 development** (large `V`, short
  documents). Document where the fixed-order cache drowns in estimation noise — this is the empirical
  setup that PPM (item 2.4) must beat.

**Acceptance criteria**
- Character-level: cache produces a positive, reproducible bits/symbol reduction over global-only,
  with a visible warm-up curve.
- Word-level: report the result honestly even if the gain is small or negative; identify whether the
  bottleneck is sparsity (contexts don't repeat) or weak burstiness.
- A short written "regime map": when does the fixed-order cache help, and when does it not?

**Risks / notes**
- Large `V` makes order-1 contexts sparse; expect the unigram cache to do most of the work here,
  mirroring the historical cache-model literature.
- The current `global_dist` backs off only to uniform; on large `V` this is weak (see 2.2).

### 2.2 ⬜ Robust global smoothing / back-off for large vocabularies

**Why.** Add-$\alpha$-to-uniform is fine for `V = 12` but a poor global baseline for real word-level
vocabularies, which would unfairly flatter the cache. We want the global model to be a *strong*
baseline so the cache's gain reflects real in-context information, not a weak opponent.

**Tasks**
- Add interpolated back-off (e.g., order-$k$ → order-$(k{-}1)$ → … → unigram), or Kneser–Ney-style
  smoothing, behind the existing `global_dist` interface.
- Keep the function signature stable so `evaluate` and the combiners don't change.

**Acceptance:** global-only bits/symbol improves on real text vs. add-$\alpha$; cache gains are
re-measured against this stronger baseline.

### 2.3 ⬜ Adaptive combination weight & diagnostics

**Why.** Fixed $\lambda$ and fixed prior strength $a$ are crude. We want to (a) tune them properly
and (b) visualize how much the model leans on the cache over time.

**Tasks**
- Tune $\lambda$ / $a$ on held-out data (simple grid or EM for the interpolation weight).
- Log the effective cache weight $1 - a/(n_c + a)$ per position and plot it — this is a direct
  read-out of "how much is the model trusting its context right now."
- Optional: make $\lambda$ context-dependent (lean on the cache more where it has more evidence).

**Acceptance:** a plot of "reliance on context vs. position," and tuned weights that match or beat
the hand-set values from stage 1.

### 2.4 ⬜ PPM / induction predictor  *(FINAL ITEM)*

**Why this is last.** It is the payoff. Items 2.1–2.3 will have shown, with real numbers, the core
weakness of a *fixed-order* cache: it must pick one order and thereby trade specificity against
estimability (stage-1 §7.3), and it collapses in the sparse, large-`V` regime (item 2.1). The fix is
a **variable-order** local model.

**What to build**
- A local predictor that, at each step, finds the **longest suffix of the current sequence that has
  occurred before** and predicts its continuation, **backing off** to shorter suffixes when the long
  match is unseen. This is **Prediction by Partial Matching (PPM)**; it is also, structurally, what a
  transformer **induction head** computes ("saw `A B` … now see `A` → predict `B`").
- Slot it in as a drop-in alternative to the fixed-order cache, combined with the global model through
  the *same* interpolation/Dirichlet machinery, so results are directly comparable.

**Acceptance criteria**
- On the stage-1 synthetic source, PPM matches or beats the best fixed-order cache **without being
  told the order** — i.e., it discovers the right effective order per context.
- In the **harsh regime from item 2.1**, PPM produces a positive gain where the fixed-order cache was
  flat or negative.
- On real text, PPM beats the fixed-order cache at word/subword level, where variable-length matching
  matters most.

**Stretch goals**
- Add an explicit "copy long verbatim spans" test (e.g., a repeated passage) to show PPM/induction
  capturing *structure and copying*, not just frequency — the capability that finally separates this
  toy from a plain cache and most closely mirrors real in-context learning.
- Write the closing section of the theory doc tying the measured PPM behaviour back to induction heads
  and the Bietti et al. global-vs-in-context picture.

---

## 3. Suggested milestones

| Milestone | Contents | Exit criterion |
|---|---|---|
| **M1 — Stage 1 (done)** | 1.1–1.6 | Three experiments reproduce; figure generated |
| **M2 — Real text** | 2.1 (+ 2.2 if needed) | Regime map written; char-level gain confirmed |
| **M3 — Tuning** | 2.3 | Context-reliance plot; tuned weights |
| **M4 — Stage 2 (PPM)** | 2.4 | PPM beats fixed cache in the harsh regime, order-free |

---

## 4. Testing & reproducibility checklist

- [ ] Every experiment seeded (`np.random.default_rng(seed)`) and the seed recorded.
- [ ] `evaluate` returns identical numbers on repeat runs with a fixed seed.
- [ ] Predictive distributions asserted to sum to 1 and be strictly positive (guard against
      smoothing bugs).
- [ ] Combiners verified to reduce to the global model on an empty cache.
- [ ] Real-text adapter has a round-trip test (ids → tokens → ids).
- [ ] PPM back-off verified to never return probability 0 (must always reach a smoothed base).
