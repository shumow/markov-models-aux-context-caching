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
  ├─ BackoffModel         interpolated Witten-Bell back-off; strong global baseline (item 2.2)
  ├─ predictive dists     global_dist (dispatches add-alpha vs back-off), combine_linear/_dirichlet
  ├─ evaluate             prequential bits/symbol, overall + per-position buckets
  ├─ reliance_curve       diagnostic: effective cache weight n_c/(n_c+a) by position (item 2.3)
  ├─ Predictor + generate caller-configurable approach; autoregressive generate / suggest (item 2.5)
  ├─ PpmPredictor         variable-order online predictor; approach="ppm" (item 2.6)
  └─ evaluate_predictor / tune_ppm   approach-agnostic scorer + held-out PPM escape tuning (items 2.6/3.2)

demo_stage1.py             # driver: 3 experiments + figure (synthetic source)
results/stage1_results.png # warm-up curve, burstiness sweep, order sweep

text_adapter.py            # thin token<->id adapter (char/word); keeps core text-agnostic
fetch_corpus.py            # download + clean a public-domain Gutenberg book into data/
demo_stage2_realtext.py    # item 2.1 driver: real-text regime map + figure
results/stage2_realtext.png
demo_smoothing.py          # item 2.2 driver: add-alpha vs Witten-Bell back-off + figure
results/stage2_smoothing.png
demo_tuning.py             # item 2.3 driver: held-out weight tuning + reliance diagnostic + figure
results/stage2_tuning.png

gui_app.py                 # item 2.4: Streamlit interactive demo (knobs + 3 tabs)
demo_generate.py           # item 2.5: text generation + predictive-text suggestion
demo_ppm.py                # item 2.6: PPM vs cache (synthetic / copy test / real text) + figure
results/stage2_ppm.png
demo_ppm_tuned.py          # item 3.2: held-out self-tuning of the PPM escape + figure
results/stage3_ppm_tuned.png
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
> the minimum scaffolding real text forces on us before PPM is worth building. An **interactive
> GUI demo (item 2.4)** lands just before the generator: it builds on the 2.3 diagnostics and the
> 2.1 real-text source. The **stream generator (item 2.5)** turns the predictor into an
> autoregressive text generator / predictive-text engine, and — crucially — it establishes the
> **caller-configurable predictor seam**: the prediction *approach* (global / linear / dirichlet,
> and later PPM) is selected by the caller, the original Markov code is never replaced, and all of
> generation, scoring, and suggestion share one interface. **PPM (item 2.6)** then drops in as one
> more selectable approach behind that seam, with no changes to existing code.

### 2.1 ✅ Stress-test on real tokenized text  *(done)*

**Why now.** Stage 1 lives in a friendly regime (small `V`, long documents, strong local structure).
Real text is the opposite: large vocabulary, sparse repetition, weaker and messier local structure.
We need to know how much of the stage-1 story survives contact with reality before adding complexity.

**Result (see [04_realtext_results.md](04_realtext_results.md)).** Built on *Pride and Prejudice*
(Gutenberg #1342) via `text_adapter.py` (token↔id, round-trip tested) + `fetch_corpus.py`; core
library untouched. Headline: **the fixed-order cache is marginal-to-harmful on real prose.** With the
stage-1 default weight `a=1` it *hurts* in both regimes (char −0.357, word −0.456 bits/symbol); even
oracle-tuned the gain is ≤0.03 bits — versus stage 1's +1.06. There is **no warm-up curve**, and the
bottleneck is **weak within-window burstiness vs. a now-strong global model**, not sparsity alone
(char-level repeats contexts plenty and still gains nothing). The stage-1 `pi_ctx` burstiness sweep is
replaced by a **trust sweep** over Dirichlet `a`, exposing that the gain is dominated by `a`, not the
data. This flat, marginal result is exactly the empirical gap PPM (item 2.6) must close. Artifacts:
`demo_stage2_realtext.py`, `results/stage2_realtext.png`.

**Tasks**
- Choose a tokenization and a corpus. Start with **character-level** (small `V`, contexts repeat —
  most likely to show a clean cache gain), then **word-level** or subword (large `V`, the hard case).
  Use a public-domain text (e.g., a Project Gutenberg book) split into "documents" (chapters/pages).
- Add a thin **adapter** mapping tokens → integer ids and back; keep the core library untouched.
- Re-run all three stage-1 experiments on real text and record bits/symbol vs. the global baseline.
- **Re-run in the harsh regime that broke the cache during stage-1 development** (large `V`, short
  documents). Document where the fixed-order cache drowns in estimation noise — this is the empirical
  setup that PPM (item 2.6) must beat.

**Acceptance criteria**
- ~~Character-level: cache produces a positive, reproducible bits/symbol reduction over global-only,
  with a visible warm-up curve.~~ *Falsified, and recorded as the result*: the reduction is marginal
  (+0.004, oracle-tuned) and there is **no** warm-up curve. We report this honestly rather than tuning
  it into looking good.
- ✅ Word-level: reported honestly (gain negative at `a=1`, marginal when tuned); bottleneck identified
  as weak burstiness against a strong global baseline (aggravated at `a=1` by over-trusting the cache).
- ✅ A short written "regime map" — [04_realtext_results.md](04_realtext_results.md).

**Risks / notes**
- Large `V` makes order-1 contexts sparse; expect the unigram cache to do most of the work here,
  mirroring the historical cache-model literature.
- The current `global_dist` backs off only to uniform; on large `V` this is weak (see 2.2).

### 2.2 ✅ Robust global smoothing / back-off for large vocabularies  *(done)*

**Why.** Add-$\alpha$-to-uniform is fine for `V = 12` but a poor global baseline for real word-level
vocabularies, which would unfairly flatter the cache. We want the global model to be a *strong*
baseline so the cache's gain reflects real in-context information, not a weak opponent.

**Tasks**
- ✅ Added `BackoffModel` — interpolated **Witten-Bell** back-off over orders $0..k$ (hyperparameter-free,
  returns a proper normalized distribution). Chosen over Kneser–Ney for pedagogical clarity; KN is a
  stretch goal.
- ✅ Kept the interface stable: `global_dist` now *dispatches on model type*, so `evaluate` and the
  combiners are untouched. Stage-1 numbers reproduce exactly (no regression).

**Result (driver: `demo_smoothing.py`, figure: `results/stage2_smoothing.png`).**
Global-only bits/symbol improves vs. add-$\alpha$, dramatically where it matters — **word-level
(large `V`): 8.481 → 7.224, a +1.258 bit gain**; char-level barely moves (+0.011, since add-$\alpha$
is already fine at `V = 91`). Re-measured against this stronger baseline the cache's already-marginal
gain **shrinks further** (word best-gain +0.024 → +0.015), confirming that add-$\alpha$ was flattering
the cache. The fair opponent for PPM (item 2.6) is now this back-off model, not add-$\alpha$-to-uniform.

**Acceptance:** ✅ global-only improves on real text vs. add-$\alpha$; ✅ cache gains re-measured
against the stronger baseline.

### 2.3 ✅ Adaptive combination weight & diagnostics  *(done)*

**Why.** Fixed $\lambda$ and fixed prior strength $a$ are crude. We want to (a) tune them properly
and (b) visualize how much the model leans on the cache over time. Item 2.1 made this urgent: the
real-text cache gain is dominated by $a$, and the numbers so far use an *oracle* $a$ tuned on the
test set — this item replaces that with honest held-out tuning.

**Tasks**
- ✅ Grid-tune $\lambda$ / $a$ on a **dev split carved out of the training data** (refit the global
  model on all training data before touching test) — the honest protocol, in `demo_tuning.py`.
- ✅ Added `reliance_curve` to the core library: the effective cache weight $n_c/(n_c + a)$ per
  position, prequential — "how much is the model trusting its context right now."

**Result (driver: `demo_tuning.py`, figure: `results/stage2_tuning.png`).**
- *Synthetic:* held-out tuning gives Dirichlet $a^\*=5$ and linear $\lambda^\*=0.3$, both **beating**
  the stage-1 hand-set values on test (Dirichlet 2.514 → 2.436; linear 2.511 → 2.476).
- *Real text (word-level, back-off global):* honest held-out $a^\*=100$ recovers the same +0.015
  gain the item-2.1 *oracle* $a=50$ found — now principled rather than peeking at test.
- *Diagnostic:* reliance **climbs 0.28 → 0.86** on the synthetic source (context genuinely takes over)
  but stays **~0.01** on real text — tuning *learns* to distrust a cache with nothing to add. This
  single contrast is the project's thesis in one picture.

**Acceptance:** ✅ a "reliance on context vs. position" plot; ✅ tuned weights beat the hand-set values.

### 2.4 ✅ Interactive GUI demo (Streamlit)  *(done)*

> **Built:** `gui_app.py` (`streamlit run gui_app.py`). Sidebar knobs + a live `L/V` regime
> indicator (green/amber/red); three tabs — **Warm-up curve** (bits/symbol and reliance vs.
> position), **Streaming view** (step a single document; global/cache/combined bars with the true
> next symbol marked, running surprise + reliance gauge, prequential), and **Sweeps** (burstiness +
> cache-order, behind a Run button). Pure view layer over `markov_cache.py` (core untouched);
> `@st.cache_resource` for the corpus build + global fit; method list and data source kept
> pluggable so PPM (2.6) and real-text slot in later. Verified headlessly with Streamlit's `AppTest`
> (all tabs + method/model switches + streaming step + sparse regime + sweeps run exception-free) and
> a live server boot (`/_stcore/health` → 200).

**Why.** The whole project is pedagogical, and the payload is the *split* between baked-in
knowledge and in-context adaptation. The static 3-panel figure shows the *conclusions*; an
interactive GUI lets a learner **turn the knobs and watch the cause** — the single biggest
teaching multiplier available before PPM. It also gives every later result (real-text, tuned
weights, eventually PPM) an immediate, shareable front-end.

**Stack.** **Streamlit** (`streamlit run gui_app.py`): pure-Python, browser-based, sliders +
live charts with minimal code, and a URL that can be shared with students. Charts via the
existing matplotlib (or Altair). New dependency: `streamlit` (add to `requirements.txt`).

**Design invariant.** `gui_app.py` is a **pure driver/view layer** — it imports `markov_cache.py`
and never modifies it. The single-document streaming view must preserve **prequential discipline**
(score the symbol, *then* let the cache observe it), reusing the public API (`global_dist`,
`combine_linear`, `combine_dirichlet`, `MarkovCounts.observe`). The core library stays
text-agnostic. Build it **forward-compatible**: the data source is pluggable (synthetic now,
real-text adapter from 2.1 later) and the combination method is a selectable list that PPM
(item 2.6) can join with no GUI rework.

**Views to build**
- **Knob panel** — `V`, model/cache order, `pi_ctx`, `doc_len`, concentrations `G`/`D`, seed,
  combination method, and `λ` / Dirichlet `a`. Plus a **regime indicator**: show `L/V` with a
  green/red "cache should help / cache will be noise" hint (the tutorial's rule of thumb, live).
- **Live warm-up curve** — bits/symbol vs. position (Experiment 1), redrawn as knobs change;
  global-only flat line vs. descending cache lines.
- **Single-document streaming view (the centerpiece)** — step/play through one document
  symbol-by-symbol. At each step render the three predictive distributions (global / cache /
  combined) as side-by-side bars with the *true next symbol* highlighted, a running bits/symbol
  meter, and an **"effective cache weight" gauge** $1 - a/(n_c+a)$ = "how much the model is
  trusting context right now" (the visual form of the 2.3 diagnostic).
- **On-demand sweeps** — burstiness and cache-order sweeps (Experiments 2–3) behind a "Run"
  button, since they recompute many `evaluate` passes and are too slow to run on every slider move.

**Tasks**
- Add `gui_app.py` and a `streamlit` entry to `requirements.txt`; document `streamlit run gui_app.py`
  in the README and tutorial.
- Factor the stage-1 experiments so the GUI and `demo_stage1.py` call the *same* computation
  functions (no logic duplicated between driver and GUI).
- Cache expensive computations across reruns (e.g., Streamlit `@st.cache_data` on corpus build and
  global-model fit keyed by the knobs) so the UI stays responsive.

**Acceptance criteria**
- ✅ The warm-up curve and streaming view update live as the knobs move; the regime indicator flips
  to red and the warm-up gain collapses when pushed into the sparse regime (large `V`, short `doc_len`).
- ✅ The streaming view replays the document prequentially with the *same* `global_dist` / combiner
  calls as `evaluate` (score-then-observe), so its running bits/symbol matches the library by construction.
- ✅ No changes to `markov_cache.py` were required to ship the GUI (it only *reads* the public API).

**Risks / notes**
- Streamlit's rerun-on-interaction model makes naïve full sweeps slow; lean on caching and the
  "Run sweep" button, and keep the live-updating views to single-pass computations.
- The streaming animation needs `st.session_state` (or a placeholder + loop) to hold position
  between reruns; keep that state-management contained to `gui_app.py`.

### 2.5 ✅ Stream generator & predictive-text suggestion  *(done)*

> **Built (driver: `demo_generate.py`).** Added `CachePredictor`, `make_predictor`, `generate`,
> `suggest` to `markov_cache.py` — purely additive; `MarkovCounts` / `BackoffModel` / `evaluate` are
> untouched and stage-1 numbers are unchanged. The caller picks the **approach** at the call site
> (`make_predictor(model, approach="global"|"linear"|"dirichlet")`); `generate` samples
> autoregressively (prequential), `suggest` returns top-k next symbols. Demo: char-level text
> generation (global vs. +cache diverge once the cache engages — visible burstiness) and word-level
> predictive text (`'my dear'` → `, lizzy sir aunt miss`). Verified reproducible under a fixed seed,
> approach-selectable (global≠dirichlet stream), and `suggest` descending/valid. PPM (2.6) plugs into
> this exact seam via `approach="ppm"`.

**Why.** So far the library only *scores* given sequences. Turning it into an **autoregressive
generator** (sample the next symbol from the predictive distribution, observe it, repeat) makes the
same machinery usable for **text generation** and **predictive-text suggestion** (top-k next
symbols) — and it forces the architecture the rest of the project needs: a **caller-configurable
predictor** that the original Markov code plugs into rather than being replaced by.

**Design (the key requirement).**
- **Keep all existing code in place.** `MarkovCounts`, `BackoffModel`, the combiners, and `evaluate`
  are untouched. The new pieces are *additive*.
- A **`Predictor` seam**: an object exposing `.dist(history)` / `.observe(history, symbol)` /
  `.reset()`. `CachePredictor` implements it over the existing global model + cache + combiner, and
  `make_predictor(global_model, approach=…)` lets the **caller select the approach**
  (`global` / `linear` / `dirichlet` now; `ppm` arrives in 2.6) without touching call sites.
- `generate(predictor, length, rng, prompt=…)` streams symbols prequentially (score-then-observe,
  the inference-time discipline); `suggest(predictor, history, k)` returns the top-k next symbols —
  i.e. predictive text. Text-agnostic: integers in/out, decoded by `text_adapter`.

**Tasks**
- Add `CachePredictor`, `make_predictor`, `generate`, `suggest` to `markov_cache.py` (reusing
  `global_dist` / `combine_*`, so no prediction math is duplicated).
- `demo_generate.py`: char-level text generation (global-only vs. +cache, decoded to real text) and
  word-level predictive-text suggestion, switching approach via the caller config.

**Acceptance criteria**
- `generate` produces a valid symbol stream of the requested length; with a char-level model on real
  text it yields locally English-looking output, and switching `approach` changes it as expected.
- `suggest` returns a descending-probability top-k that sums into a valid distribution.
- Zero changes to `MarkovCounts` / `BackoffModel` / `evaluate`; the approach is selected by the caller.

### 2.6 ✅ PPM / induction predictor  *(FINAL ITEM — done)*

> **Built (driver: `demo_ppm.py`, figure: `results/stage2_ppm.png`, writeup:
> [05_ppm_results.md](05_ppm_results.md)).** `PpmPredictor` — variable-order, built online from the
> current sequence, interpolated with an **absolute-discounting** escape down to the **global model**
> (the mirror image of `BackoffModel`). Plugged into the item-2.5 seam as `approach="ppm"`; the
> original cache code is untouched and stage-1 numbers are unchanged. Results: **(A)** order-free PPM
> beats every mis-specified fixed-order cache and is within +0.545 of the oracle-perfect order-1 cache,
> untuned; **(B)** on the verbatim-copy test it drives the repeats to **~0 bits** (overall 1.28 vs.
> 1.88 for an order-3 cache), order-free — the induction-head payoff; **(C)** on real prose naive PPM
> hurts (over-trusts weak low-order local counts vs. a strong global) while a long-range PPM
> (`min_order` ≈ global order) is ~neutral — prose has little within-doc verbatim recurrence, the
> item-2.1 lesson once more. Never returns 0 (escapes to the strictly positive global). Closing theory
> section added to [01_theory.md](01_theory.md) (§8½).

**Why this is last.** It is the payoff. Items 2.1–2.3 showed, with real numbers, the core weakness of
a *fixed-order* cache: it must pick one order and thereby trade specificity against estimability
(stage-1 §7.3), and it collapses in the sparse, large-`V` regime (item 2.1). The fix is a
**variable-order** local model.

**What to build**
- A local predictor that, at each step, finds the **longest suffix of the current sequence that has
  occurred before** and predicts its continuation, **backing off** to shorter suffixes when the long
  match is unseen. This is **Prediction by Partial Matching (PPM)**; it is also, structurally, what a
  transformer **induction head** computes ("saw `A B` … now see `A` → predict `B`").
- Implement it as a **`PpmPredictor` behind the item-2.5 `Predictor` seam** (`approach='ppm'`): a
  drop-in *selectable* alternative to the fixed-order cache, combined with the global model through
  the *same* machinery, so the original code stays in place and results are directly comparable.

**Acceptance criteria** *(honest outcomes)*
- ✅/➖ On the stage-1 synthetic source, order-free PPM **beats every mis-specified fixed order** and is
  within +0.545 of the *oracle-perfect, oracle-tuned* order-1 cache — it discovers the right effective
  order, but cannot beat a correctly-specified cache on a source with no higher-order structure (the
  cost of generality; reported honestly).
- ➖ In the harsh real-prose regime PPM is **~neutral, not a positive gain** — there is little local
  structure of *any* order there for either model. The positive gain shows up where variable-order
  structure actually exists: the copy test below.
- ➖ On real text PPM does **not** beat the fixed cache (both ≈ the strong global); naive PPM hurts.
  Recorded honestly rather than tuned to look good.

**Stretch goals**
- ✅ **Copy long verbatim spans** — made the centerpiece (experiment B): PPM copies repeated passages to
  ~0 bits, order-free, where a fixed low-order cache cannot. This is the capability that separates the
  toy from a plain cache and most closely mirrors in-context learning.
- ✅ Closing section of the theory doc ([01_theory.md](01_theory.md) §8½) tying measured PPM behaviour
  back to induction heads and the Bietti et al. global-vs-in-context picture.

---

## 2-bis. Stage 3 — productionizing the predictor

Stage 2 ended with `PpmPredictor` working but only reachable from `demo_ppm.py`, and with a known
footgun (naive PPM hurts on real text unless `min_order` is hand-set). Two follow-ons close those gaps.
Both keep the design invariants: original code untouched, approach caller-selectable, prequential.

### 3.1 ✅ PPM in the interactive GUI + a live copy demonstration  *(done)*

> **Built.** `gui_app.py` rewritten onto the predictor seam (`make_predictor` / `evaluate_predictor`):
> all four approaches — global / linear / dirichlet / **ppm** — share one path. PPM is selectable with
> its own knobs (max order, min order, discount). Added a streaming **data-source toggle** (synthetic
> vs. *repeated passage*); on the repeated passage with `approach=ppm`, the streaming surprise collapses
> across copies (measured **4.15 → 0.36 → 0.01 → 0.00 bits**) while an order-1 cache plateaus at ~2.3 —
> induction, live. Reliance gauge generalized via the new additive `local_reliance(history)` on every
> predictor (PPM hits ~1.0 on a verbatim repeat). Verified with AppTest across all PPM paths; stage-1
> numbers unchanged.

**Why.** The induction/copy result is the project's most striking moment, and it currently lived only
in a terminal table. The GUI now lets a learner *select* `approach="ppm"` and *watch* it copy.

**Tasks**
- Add `"ppm"` to the GUI's combination-method selector, with its own knobs (max order, min order,
  discount) shown only in PPM mode.
- Refactor the warm-up and streaming views onto the **predictor seam** (`make_predictor` +
  `evaluate_predictor`) so every approach — including PPM — flows through one code path. The streaming
  view shows the global (escape base) vs. combined (PPM) distribution and the reliance gauge.
- Add a **streaming data-source toggle**: `synthetic` vs. `repeated passage (copy test)`. On the
  repeated passage, stepping through visibly drives PPM's surprise toward ~0 on the second/third copy
  while a fixed-order cache stays high — induction, live.
- Generalize the reliance read-out to any predictor (`local_reliance(history)` = 1 − weight on the
  global escape), so the gauge is meaningful for PPM too.

**Acceptance**
- PPM is selectable and renders all three tabs without error (AppTest); on the repeated-passage source
  the streaming surprise drops across copies for PPM and not for the order-1 cache.
- No changes to the scoring/predictor *math* in `markov_cache.py` beyond the additive `local_reliance`.

### 3.2 ✅ Self-tuning PPM escape (safe by default on real text)  *(done)*

> **Built (driver: `demo_ppm_tuned.py`, figure: `results/stage3_ppm_tuned.png`).** Added
> `tune_ppm(dev_docs, global_model, ...)` to the core: a held-out grid search over (`min_order`,
> `discount`) returning the best config for `make_predictor`. Held-out selection **auto-picks the
> regime**: synthetic → `min_order=1` (the true order), copy test → `min_order=3` (full copy power),
> real char → `min_order=5` (just above the order-4 global), real word → `min_order=2`. Result: the
> naive-PPM blow-up is gone (char **3.640 → 1.888 ≈ global 1.887**; word 7.735 → 7.223) while the copy
> win is kept and even improved (1.281 → 1.136) — all with no hand-set knob. Stage-1 numbers unchanged.

**Why.** Naive PPM (`min_order=0`) over-trusts weak within-document low-order counts against a strong
global model and blows up on prose; long-range PPM is safe but must be hand-configured. We want PPM to
pick a regime-appropriate escape **automatically**, on held-out data, the way item 2.3 tuned the cache
weight — removing the footgun without manual knobs.

**Tasks**
- Add `tune_ppm(dev_docs, global_model, *, grid)` that grid-searches the escape configuration
  (`min_order`, `discount`, `max_order`) on a dev split and returns the best by dev bits/symbol —
  mirroring item 2.3's honest protocol (tune on dev, refit/evaluate on test).
- `demo_ppm_tuned.py`: show held-out tuning **auto-selects** the regime: `min_order≈0` on the copy test
  (keeps full copy power), `min_order≈global order` on real prose (neutral, no blow-up), low on the
  synthetic source — all without hand-setting anything.

**Acceptance (honest).**
- Tuned PPM is **never worse than the global** on real text (the naive-PPM blow-up is gone) and
  **retains the copy win** on the copy test — selection is automatic.
- We do *not* claim tuned PPM beats the global on ordinary prose: there is little exploitable local
  structure there (the item-2.1 finding). The deliverable is **safety + regime-adaptivity**, reported
  honestly.

---

## 3. Suggested milestones

| Milestone | Contents | Exit criterion |
|---|---|---|
| **M1 — Stage 1 (done)** | 1.1–1.6 | Three experiments reproduce; figure generated |
| **M2 — Real text** | 2.1 + 2.2 | ✅ Regime map written; cache marginal-to-harmful; back-off baseline (+1.26 bits at word level) |
| **M3 — Tuning** | 2.3 | ✅ Context-reliance plot; held-out tuned weights beat hand-set |
| **M4 — GUI demo** | 2.4 | ✅ Streamlit app: knobs + warm-up curve + streaming view + sweeps; verified via AppTest |
| **M5 — Generator** | 2.5 | ✅ Caller-configurable predictor seam; text generation + predictive-text suggestion |
| **M6 — Stage 2 (PPM)** | 2.6 | ✅ PPM copies verbatim spans to ~0 bits order-free; discovers the order; honest on prose |
| **M7 — PPM in the GUI** | 3.1 | ✅ PPM selectable; repeated-passage streaming drives surprise 4.15→0.00 across copies |
| **M8 — Self-tuning PPM** | 3.2 | ✅ Held-out tuning auto-picks min_order per regime; safe on prose (char 3.64→1.89), keeps the copy win |

---

## 4. Testing & reproducibility checklist

All items below are verified empirically by `verify_reproducibility.py` (`python3
verify_reproducibility.py` → 10/10 PASS); run it after any change to the core or drivers.

- [x] Every experiment seeded (`np.random.default_rng(seed)`) and the seed recorded — every
      driver that uses an RNG seeds it explicitly; `demo_stage2_realtext.py` is deterministic
      (no RNG) and so needs none.
- [x] `evaluate` returns identical numbers on repeat runs with a fixed seed.
- [x] Predictive distributions asserted to sum to 1 and be strictly positive (guard against
      smoothing bugs) — checked for add-α global, Witten-Bell global, linear, dirichlet, and PPM.
- [x] Combiners verified to reduce to the global model on an empty cache (both the `combine_*`
      functions and the `CachePredictor`/`PpmPredictor` seam).
- [x] Real-text adapter has a round-trip test (ids → tokens → ids) — char and word levels.
- [x] GUI streaming view's running bits/symbol cross-checks against `evaluate_predictor()` on the
      same document (the streaming loop is the same prequential score-then-observe).
- [x] `generate` is reproducible under a fixed seed; `suggest` returns a descending, valid top-k.
- [x] Switching the predictor `approach` changes behaviour without touching `MarkovCounts`/`evaluate`
      (global/dirichlet/ppm streams differ; stage-1 numbers unchanged).
- [x] PPM back-off verified to never return probability 0 (escapes to the strictly positive global).
