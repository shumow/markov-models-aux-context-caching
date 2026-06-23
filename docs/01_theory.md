# A Toy Model of Context: Augmenting a Markov Model with a Markov "Cache"

*A pedagogical write-up for junior undergraduates in mathematics or computer science.*

---

## 1. The question, in one paragraph

A large language model (LLM) seems to know two different kinds of thing. First, it has
**baked-in knowledge** from training — grammar, facts, the statistics of the language —
stored in its fixed weights. Second, it can **adapt to the document in front of it**:
if you invent a new name or a new pattern in your prompt, the model picks it up and uses
it a few sentences later, even though that pattern was never in its training data. That
second ability lives in the **context window**. This note builds the smallest honest model
of that split: a fixed **global** Markov model (standing in for the weights) augmented by a
small **cache** Markov model estimated live from the current sequence (standing in for the
context window). Our goal is to understand *how* you combine the two, *why* it helps, and
*where* the analogy breaks — which is what motivates the next stage.

---

## 2. Background: Markov models as predictors

### 2.1 Sequences and next-symbol prediction

Fix a finite alphabet (a "vocabulary") of $V$ symbols. A document is a sequence
$x_1, x_2, \dots, x_T$ of symbols. A **language model** is just a rule that, given the symbols
seen so far, assigns a probability to each possible next symbol:

$$
P(x_t \mid x_1, x_2, \dots, x_{t-1}).
$$

If your model assigns high probability to the symbols that actually come next, it is a good
predictor. That is the entire game.

### 2.2 The Markov assumption

Conditioning on the *entire* history is intractable, so we make the **order-$k$ Markov
assumption**: the next symbol depends only on the previous $k$ symbols.

$$
P(x_t \mid x_1, \dots, x_{t-1}) \;\approx\; P(x_t \mid x_{t-k}, \dots, x_{t-1}).
$$

We call the block $c = (x_{t-k}, \dots, x_{t-1})$ the **context**. An order-1 model (a
*bigram* model) conditions on a single previous symbol; an order-0 model (a *unigram* model)
ignores history entirely and just uses symbol frequencies.

### 2.3 Estimating the probabilities from counts

Given a training corpus, the obvious estimate is the **maximum-likelihood (MLE)** one — just
count and divide. Let $N(c, w)$ be the number of times symbol $w$ followed context $c$, and
$N(c) = \sum_w N(c,w)$. Then

$$
\hat P(w \mid c) = \frac{N(c, w)}{N(c)}.
$$

This has a fatal flaw: any pair you never saw gets probability $0$, which is catastrophic for
a probabilistic predictor (one zero and your whole document gets probability zero). The fix is
**smoothing**. The simplest is *add-$\alpha$* smoothing, which pretends you saw every symbol
$\alpha$ extra times:

$$
P_{\text{glob}}(w \mid c) = \frac{N(c, w) + \alpha}{N(c) + \alpha V}.
$$

With $\alpha > 0$ nothing is ever impossible, and when $c$ was never seen at all the formula
gracefully collapses to the uniform distribution $1/V$. This smoothed counter is exactly our
**global model**.

---

## 3. How do we score a predictor?

We need a single number that says "how surprised was the model by the real data." That number
is **cross-entropy**, measured in **bits per symbol**:

$$
H = -\frac{1}{T} \sum_{t=1}^{T} \log_2 P(x_t \mid \text{history}).
$$

Each term $-\log_2 P(x_t \mid \cdot)$ is the number of bits an ideal compressor would spend
encoding the true next symbol given the model's prediction. Lower is better. A model that puts
probability $1$ on the truth spends $0$ bits; a model that is maximally uncertain over $V$
symbols spends $\log_2 V$ bits. (For $V = 12$, that uniform baseline is about $3.585$ bits.)

A close cousin you may have heard of is **perplexity**, $2^{H}$, which you can read as the
"effective number of equally-likely choices" the model faced at each step. We will report bits,
because they add up cleanly and make the comparisons easy to eyeball.

---

## 4. The central analogy: a global model plus a cache

### 4.1 The cache language model

Our key move is old and well-tested. In 1990, Kuhn and De Mori introduced the **cache language
model** for speech recognition. The idea: keep a small, dynamically-updated memory of what has
appeared *recently in the current document*, and blend it with the static, corpus-trained model.
The motivation is **burstiness**: a word (or pattern) that just appeared is far more likely to
appear again than a static model expects. Mention "thermodynamics" once and you will probably
mention it again; the global model, averaged over all of English, badly underrates that.

In our toy, the cache is itself a **fixed-order Markov model**, but trained on *only the current
sequence, as it streams in*. It starts empty and updates after every symbol. It is small (few
counts, low order) precisely because a single short document does not contain much data.

### 4.2 The mapping to LLMs

| Toy model | LLM |
|---|---|
| Global Markov model (trained on corpus, frozen) | Model weights (parametric, long-term knowledge) |
| Cache Markov model (estimated live from the sequence) | Context window (in-context, short-term adaptation) |
| Combination weight ($\lambda$ or $a$) | How much the prediction leans on context vs. priors |
| Cache "warming up" as the document proceeds | In-context learning improving with more context |

This is not a loose metaphor. Recent work studies transformers in *exactly* this decomposition:
Bietti et al.'s "Birth of a Transformer" (2023) trains on sequences generated from "either global
or context-specific bigram distributions" and shows the network learns the global statistics
quickly in its weights and develops a separate **induction-head** circuit for the in-context part.
Our toy is a from-scratch, no-neural-network version of that same setup.

---

## 5. How to combine the two models

We have two distributions for the next symbol: $P_{\text{glob}}(w \mid c)$ from the corpus and
some local estimate from the cache. How should we merge them?

### 5.1 Linear interpolation (the classic cache model)

The original approach is a weighted average:

$$
P(w \mid c) = \lambda\, P_{\text{glob}}(w \mid c) + (1 - \lambda)\, P_{\text{cache}}(w \mid c).
$$

Here $\lambda \in [0,1]$ fixes, once and for all, how much you trust the global model. If the
cache has never seen the context $c$, it contributes nothing and we fall back to the global model.
Simple, and it works — but $\lambda$ is a blunt instrument: it does not know whether the cache
currently has $2$ observations or $200$.

### 5.2 The Bayesian view (an adaptive weight, for free)

A cleaner approach treats the **global model as a prior** and the **cache counts as evidence**.
With a Dirichlet–multinomial setup (the standard conjugate pair for categorical data), the
posterior predictive distribution is

$$
P(w \mid c) = \frac{n_c(w) + a\, P_{\text{glob}}(w \mid c)}{n_c + a},
$$

where $n_c(w)$ is the cache's count of $w$ after context $c$, $n_c = \sum_w n_c(w)$ is the total,
and $a > 0$ is the prior strength (in units of pseudo-counts). Look at what this does:

- When the cache is empty ($n_c = 0$) it returns the global model exactly.
- The effective weight on the global prior is $\dfrac{a}{n_c + a}$, which **shrinks automatically**
  as the cache accumulates evidence.

So the "context window fills up and takes over" behaviour is not something we tune — it falls out
of one line of Bayes. This is the version worth taking forward.

### 5.3 Why the cache must be *small*: bias and variance

There is a real tension here, and it is the classic **bias–variance trade-off**:

- The **global model** is estimated from a huge corpus, so it has **low variance** (it is stable),
  but for *this particular document* it is **biased** — it cannot know the document's quirks.
- The **cache** is estimated from one short document, so it is **unbiased** for that document's
  statistics but has **high variance** — with few samples its estimates are noisy.

The combination weight is exactly the dial that trades one for the other. And this explains why
the cache is forced to be low-order: a short context cannot support reliable high-order counts.
Coarseness is not a flaw of the cache; it is forced on us by how little data a single document
contains. Keep this in mind — it is the seed of the whole next stage.

---

## 6. The experiment

### 6.1 Why a synthetic data source

We test on a *synthetic* sequence generator rather than real text, on purpose, for stage 1. With
real text you can measure a perplexity drop but you cannot see *why* it happened or whether the
cache captured everything it theoretically could. With a synthetic source whose rules we control,
we can dial the amount of local structure from zero to high and watch the cache gain track it
exactly — turning every claim in this note into a measured fact.

### 6.2 The generator (global + per-document structure)

We build one **global** transition matrix $G$ (shared by every document). Then, for each document,
we draw a *fresh, private* transition matrix $D$. As we generate the document, at each step we flip
a coin: with probability $\pi_{\text{ctx}}$ we use the document's private rules $D$, otherwise the
global rules $G$.

The crucial consequence: because each document's $D$ is random and independent, it **averages away**
over the corpus. The global model, trained on thousands of documents, can only ever learn $G$ — the
shared part. Any document's private rules are knowable **only from that document itself**. So the
cache's measured gain *is exactly* the in-context information that the parametric model provably
cannot have. And $\pi_{\text{ctx}}$ is a clean knob on how much such information exists.

### 6.3 Honest (prequential) evaluation

We score every document left-to-right: at position $t$ we form a prediction using the global model
plus the cache **built only from positions before $t$**, score the true symbol, and *then* let the
cache observe it. The cache never peeks at the future — exactly the situation an LLM is in at
inference time.

---

## 7. Results

Running the demo (vocabulary $V = 12$, order-1 models, $\pi_{\text{ctx}} = 0.8$, 500-symbol
documents) produces three findings. The uniform baseline is $\log_2 12 \approx 3.585$ bits/symbol.

### 7.1 The cache "warms up" (the in-context-learning curve)

Overall bits per symbol:

| Model | bits/symbol |
|---|---|
| global only | 3.536 |
| global + cache (linear, $\lambda = 0.4$) | 2.493 |
| global + cache (Dirichlet, $a = 1$) | 2.481 |

But the average hides the real story. Broken out by position within the document:

- **Global only** sits flat at ~3.54 bits everywhere — it has no mechanism to adapt within a
  sequence, so where you are in the document makes no difference.
- **Cache-augmented** starts only slightly better (the cache is cold) and falls to ~2.3 bits as
  the context fills and the local transition table gets estimated.

That downward slope *is* the toy version of "the model gets better at predicting this document the
more of it it has read." This is the single most important picture for the analogy.

### 7.2 The gain tracks burstiness

Sweeping $\pi_{\text{ctx}}$ (how much local structure exists):

| $\pi_{\text{ctx}}$ | cache gain (bits saved) |
|---|---|
| 0.0 | **−0.50** |
| 0.2 | −0.34 |
| 0.4 | +0.01 |
| 0.6 | +0.47 |
| 0.8 | +1.06 |

The gain rises monotonically with how much there is to learn — and goes **negative** when there is
no local structure. With nothing to adapt to, the cache is just a noisy re-estimate of what the
global model already knows, so blending it in actively *hurts*. A cache is not free; it earns its
keep only to the extent the sequence departs from the global distribution. (This is a hint about
why real models must learn to *gate* their use of context.)

### 7.3 Matching the order matters

Our source is order-1. Sweeping the cache's order:

| cache order | bits saved |
|---|---|
| 0 (unigram) | +0.13 |
| 1 (matches source) | **+1.06** |
| 2 | +0.72 |
| 3 | +0.42 |

A unigram cache catches only shifts in symbol *frequency* and misses the *transition* structure.
But going *higher* than the true order is also worse: each longer context appears too few times in
a single document to estimate, so the data **fragments** and variance explodes. A single fixed
order forces one global compromise on the whole document.

---

## 8. Where the analogy breaks — and what comes next

Everything in stage 1 is **burstiness and repetition of fixed-width contexts**. That is a real but
*narrow* slice of what a context window does, and §7.3 shows the structural reason for the narrowness:
a fixed-order cache cannot simultaneously want long contexts (specific, low bias) and short ones
(well-estimated, low variance). It is stuck at one order.

The natural fix — and the thing that turns "cache" into something genuinely **induction-head-like** —
is to make the order **variable per prediction**: find the *longest* suffix of the current sequence
that has occurred before, and predict whatever followed it last time, backing off to shorter matches
when the long one is unseen. This is **Prediction by Partial Matching (PPM)** from data compression
(Cleary & Witten, 1984), and it is essentially what a transformer's **induction head** computes. It
dissolves the order-selection problem §7.3 exposed, and it lets the local model capture *structure
and copying*, not just repetition. That is stage 2, and the limitation we measured here is exactly
its motivation.

---

## 8½. Stage 2 realized: what PPM actually did

We built it (`PpmPredictor`; results in [05_ppm_results.md](05_ppm_results.md)). Three things came
out, and together they sharpen the analogy rather than just confirming it.

**It discovers the order.** On the order-1 synthetic source, PPM — never told the order, never tuned —
beat every *mis-specified* fixed-order cache and came within half a bit of the oracle-perfect order-1
cache. It cannot *beat* a cache that was handed the exactly-right order on a source with no
higher-order structure; probing for structure that isn't there costs a little. That is the §7.2 lesson
again ("a cache earns its keep only to the extent the sequence departs from the global distribution"),
now stated for *order* instead of for *burstiness*.

**It copies — and that is the real jump.** Give it a passage repeated verbatim and PPM drives the cost
of the repeats to **~0 bits**, order-free, where a fixed low-order cache stays near chance. *"Saw `A B`
… now see `A` → predict `B`"* — this is literally an **induction head** (Olsson et al. 2022), and the
exact in-context vs. parametric decomposition Bietti et al. (2023) find a transformer learning as a
separate circuit. The fixed cache could never do this: copying a long span *requires* a long context,
and a long context is precisely what §7.3 forbade it from estimating. Variable order is what makes
copying possible.

**It is not magic on real prose.** Pointed at a novel, a naive PPM *hurts* — re-estimating low orders
from one short document just fights a global model that already knows them — and a long-range-only PPM
is merely neutral, because ordinary prose rarely repeats itself verbatim within a few hundred
characters. So the final word of the project is the same as its first measurements (§7.2, and the
real-text regime map): **the context model is worth its cost only where the sequence carries
information the weights lack.** A real model therefore has to *gate* its use of context — lean on it
for genuine in-context structure (names, definitions, repeated spans, the document's private rules)
and ignore it otherwise. Our toy cannot learn that gate; a transformer does. That gap — between a
hand-built copier that always copies and a learned circuit that copies *when it should* — is the honest
edge of the analogy, and a good place to stop.

---

## 9. Glossary

- **Vocabulary / alphabet ($V$):** the set of distinct symbols.
- **Order-$k$ Markov model:** predicts the next symbol from the previous $k$ symbols.
- **MLE:** maximum-likelihood estimate; here, counts divided by totals.
- **Smoothing:** adjusting estimates so nothing has probability zero.
- **Cross-entropy / bits per symbol:** average surprise of the model on the true data; lower is better.
- **Perplexity:** $2^{\text{cross-entropy}}$; the effective number of choices per step.
- **Burstiness:** the tendency of recently-seen items to recur more than a static model predicts.
- **Prequential evaluation:** scoring each symbol using only the past, then updating.
- **Bias–variance trade-off:** stable-but-wrong (global) vs. right-but-noisy (cache).

---

## 10. References (for the curious)

- R. Kuhn and R. De Mori (1990). *A Cache-Based Natural Language Model for Speech Recognition.*
  IEEE Transactions on Pattern Analysis and Machine Intelligence. — origin of the cache model.
- J. Goodman (2001). *A Bit of Progress in Language Modeling.* — survey; found caching among the most
  useful perplexity-reduction techniques at small/medium data sizes.
- A. Bietti, V. Cabannes, D. Bouchacourt, H. Jégou, L. Bottou (2023). *Birth of a Transformer: A
  Memory Viewpoint.* NeurIPS. — global vs. in-context bigrams; induction heads.
- C. Olsson et al. (2022). *In-context Learning and Induction Heads.* — the circuit our stage 2 mimics.
- J. Cleary and I. Witten (1984). *Data Compression Using Adaptive Coding and Partial String Matching.*
  — PPM, the variable-order predictor for stage 2.
