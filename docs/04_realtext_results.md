# Stage 2.1 — Real-text stress test: the regime map

*Reproduce with: `python3 demo_stage2_realtext.py` (downloads a public-domain book
on first run; figure saved to `results/stage2_realtext.png`).*

Stage 1 showed the cache saving **+1.06 bits/symbol** on a synthetic source with
strong, document-private structure. This stage asks the honest question: **how
much of that survives contact with real text?** The answer is *almost none* — and
understanding *why* is the entire motivation for stage 2 (PPM / induction).

Corpus: *Pride and Prejudice* (Project Gutenberg #1342), ~729k characters,
chopped into fixed-length documents (cache resets per document), last 10% held out.

---

## 1. Headline numbers

| Regime | V | L/V | global only | gain @ `a=1` (stage-1 default) | best gain (oracle `a`) |
|---|---|---|---|---|---|
| char-level (friendly) | 91 | 5.5 | 2.721 | **−0.357** | +0.004 (`a=50`) |
| word-level (harsh) | 7049 | 0.03 | 8.481 | **−0.456** | +0.024 (`a=50`) |

Two facts dominate everything below:

1. **Out of the box, the cache *hurts* in both regimes.** With the stage-1 default
   weight `a=1`, adding the cache *costs* ~0.4 bits/symbol.
2. **Even oracle-tuned, the gain is marginal** (≤ 0.03 bits) — three orders of
   magnitude smaller than stage 1's +1.06.

> "Oracle `a`" means the Dirichlet weight was chosen on the *test* set — an
> optimistic upper bound, not an honest held-out number. Proper tuning is dev-plan
> item 2.3. Even this best case is tiny.

---

## 2. Why the stage-1 default backfires

In stage 1 the global model was nearly uniform (3.54 vs. a 3.585 uniform baseline),
so almost anything the cache added was an improvement. On real text the global
model is **strong** (char: 2.72 vs. a 6.51 uniform baseline). The Dirichlet
combiner

$$P(w\mid c) = \frac{n_c(w) + a\,P_{\text{glob}}(w\mid c)}{n_c + a}$$

gives the global prior weight `a/(n_c+a)`. With `a=1` and a few dozen cache
observations, that weight collapses toward zero — the model throws away a *good*
global prediction in favour of a *noisy* per-document estimate. The cure is a much
larger `a` (≈50), which keeps the global model in charge and lets the cache nudge
only when it has real evidence. The "right" `a` is now a first-class concern, not a
formality — see the trust-sweep panel of the figure.

## 3. The cache does not "warm up"

The stage-1 money shot was the descending warm-up curve. On real prose it is gone:

```
position bucket:      1      2      3      4      5      6      7      8
global only        2.79   2.71   2.71   2.72   2.71   2.70   2.74   2.69
+ cache (a=1)      2.87   2.94   3.03   3.11   3.12   3.15   3.21   3.19   <- gets WORSE
+ cache (a=50)     2.79   2.71   2.70   2.72   2.71   2.70   2.73   2.68   <- flat
```

At `a=1` the curve *rises* — the more the cache fills, the more it overrides the
good global model. At the tuned `a=50` it is flat: the cache neither helps nor
hurts. There is no in-context-learning curve because, within a 500-character
window of English prose, there is little document-private structure for a
fixed-order cache to discover that the global model does not already know.

## 4. The bottleneck is weak burstiness, not (only) sparsity

It is tempting to blame sparsity (the harsh word-level `L/V = 0.03`). But the
*friendly* char-level regime (`L/V = 5.5`, contexts repeat plenty) also yields
essentially zero gain. So the limiting factor is **weak within-window burstiness
relative to a strong global model**: a random window of a novel just is not very
different, in fixed-width n-gram statistics, from English at large. Tellingly, the
*word* regime — where content words like "Darcy"/"Elizabeth" genuinely recur —
gives the larger (if still tiny) tuned gain, hinting that the exploitable signal in
text is **lexical recurrence**, not fixed-order transition structure.

## 5. Why this motivates PPM (item 2.6)

A fixed-order cache can only exploit "I have seen this exact k-gram before." Real
text rarely repeats fixed-width k-grams within a window, so the cache finds nothing
— while a strong global model already covers the generic statistics. The recurrence
that *does* exist in text is **variable-length**: repeated names, phrases, and
verbatim spans. Capturing those needs a predictor that finds the *longest* matching
suffix and backs off — **Prediction by Partial Matching**, structurally the same as
a transformer **induction head**. The flat, marginal results here are precisely the
empirical gap stage 2 is built to close.

---

## 6. Acceptance check against the dev plan

- **Char-level "positive reproducible reduction with a visible warm-up curve"** —
  *not met, and that is the result*: the reduction is marginal (+0.004, oracle-tuned)
  and there is no warm-up curve. Recorded honestly rather than tuned into looking good.
- **Word-level, reported honestly with the bottleneck identified** — done: weak
  burstiness + a strong global baseline, aggravated at `a=1` by over-trusting the cache.
- **A short written regime map** — this document.

## 7. Follow-on hooks

- **Item 2.2 (robust global smoothing) — ✅ done:** the word-level global used
  add-α-to-uniform, weak at `V≈7000` (every unseen context backs off to `1/7000`).
  Replacing it with interpolated Witten-Bell back-off (`BackoffModel`) raised the
  word-level global by **+1.26 bits** (8.481 → 7.224), and the cache's best gain,
  re-measured against that fair baseline, shrank (+0.024 → +0.015) — confirming
  add-α had been flattering the cache. See `demo_smoothing.py`.
- **Item 2.3 (adaptive weight) — ✅ done:** `a` clearly must be tuned, not fixed. Redone
  with honest held-out tuning (`demo_tuning.py`): a dev split picks `a*=100` (vs. the oracle
  `a=50` here), recovering the same +0.015 gain — now principled rather than peeking at test.
  The reliance diagnostic confirms *why* it's marginal: the tuned model's effective cache
  weight stays ~0.01 on real text (vs. ~0.86 on the synthetic source).
- **Item 2.6 (PPM):** beat the fixed-order cache in exactly this harsh regime, order-free.
