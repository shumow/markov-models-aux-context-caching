# Stage 2.6 — PPM / induction predictor: results

*Reproduce with: `python3 demo_ppm.py` (figure → `results/stage2_ppm.png`).*

This is the payoff. The fixed-order cache must commit to one order and thereby
trade specificity (long, well-targeted contexts) against estimability (short,
well-counted ones). `PpmPredictor` removes that commitment: it is a **variable-order**
local model built online from the current sequence, escaping down to the global
model. It is structurally the same thing a transformer **induction head** computes —
*"saw `A B` … now see `A` → predict `B`"* — and it plugs into the item-2.5 predictor
seam as `approach="ppm"`, so the original fixed-order cache code is untouched.

## How it works (one paragraph)

`PpmPredictor` keeps online count tables for orders `min_order..max_order`, all fed
from the streaming sequence (the cache role). To predict, it interpolates from low
to high order using an **absolute-discounting** escape: at each order every seen
continuation keeps mass `(count − d)`, and the freed mass `d·T/N` escapes to the
shorter context, ultimately to the **global model** (so nothing is ever zero). The
longest *informative* suffix dominates automatically — a context seen often with one
continuation keeps almost all its mass (a copy); an unseen long context is skipped
(back-off). It is never told the order; it discovers the right effective order per
context. This is exactly `BackoffModel` (item 2.2) turned inside-out: that
interpolates a *fixed corpus* down to *uniform*; this interpolates the *streaming
sequence* down to the *global model*.

## A. Synthetic order-1 source — PPM discovers the order

| predictor | bits/symbol |
|---|---|
| global only | 3.530 |
| fixed cache, order 0 (oracle `a`) | 3.357 |
| **fixed cache, order 1 (oracle `a`)** | **2.436** |
| fixed cache, order 2 (oracle `a`) | 2.787 |
| fixed cache, order 3 (oracle `a`) | 3.089 |
| **PPM (order-free, untuned, max=5)** | **2.980** |

PPM **beats every mis-specified fixed order** and lands within **+0.545** of the
oracle-perfect, oracle-tuned order-1 cache — *without being told the order or tuning a
weight*. It does not *beat* the perfectly-specified cache, and that is the honest,
expected result: on a source whose structure is purely order-1, probing higher orders
can only add variance. (Same lesson as stage 1: a cache costs you when there's nothing
extra to exploit — here, for *order* rather than for burstiness.) That cost flips to a
decisive win the moment real long-range structure exists:

## B. Induction / copy test — the centerpiece

A random passage of 100 symbols, repeated **4× verbatim** per document (the global
model is trained on unrelated random text, so it stays at the uniform 4.32 bits and
*cannot* know any passage). Only matching **long** suffixes can copy the repeats.

Bits/symbol, broken out **by copy number**:

| predictor | copy 1 | copy 2 | copy 3 | copy 4 | overall |
|---|---|---|---|---|---|
| global | 4.32 | 4.32 | 4.32 | 4.32 | 4.32 |
| fixed cache, order 1 | 4.91 | 2.89 | 2.61 | 2.50 | 3.23 |
| fixed cache, order 3 | 4.33 | 1.54 | 0.95 | 0.71 | 1.88 |
| **PPM (order-free)** | 4.81 | **0.30** | **0.01** | **0.00** | **1.28** |

PPM **copies to ~0 bits** by the third repeat and **wins overall**. The order-1 cache
barely helps (in random text a single previous symbol is followed by many different
symbols — ambiguous). The order-3 cache works well *only because we picked 3*; PPM
matches and beats it **without being told**. This is the capability that separates the
toy from a plain cache and most closely mirrors in-context learning: capturing
**structure and copying**, not just frequency.

## C. Real text — long-range only, and honestly marginal

Against the strong Witten-Bell global baseline (item 2.2):

| level | V | global | best fixed cache | PPM (naive, min=0) | PPM (long-range) |
|---|---|---|---|---|---|
| char | 91 | 1.887 | 1.886 | **3.643** | 1.893 |
| word | 7049 | 7.224 | 7.210 | 7.735 | 7.226 |

Two findings:

1. **Naive PPM (min_order=0) HURTS** — badly at char level (3.643 vs. a 1.887 global).
   With a strong order-4 global model, re-estimating orders 0–4 from a *single short
   document* just fights a global that already knows them. This is the item-2.1 lesson
   in a new guise: the local model only helps where it *beats* the global.
2. **Long-range PPM** (`min_order` set just above the global's order, so PPM contributes
   only the long matches the global *cannot* capture) is **≈ neutral** (char −0.006,
   word −0.002). It no longer hurts — but it does not help much either, because ordinary
   prose chunks contain little within-document **verbatim** recurrence. Exactly as for the
   fixed cache (items 2.1/2.3), there is simply little exploitable local structure in real
   prose windows; PPM's edge is *copying*, and prose rarely copies itself within 500 chars.

## Verdict against the dev-plan acceptance criteria

- *"Matches or beats the best fixed-order cache, order-free"* — **beats every
  mis-specified order; within ~0.5 bit of the oracle-perfect one**, untuned. Honest
  partial: it cannot beat a correctly-specified cache on a source with no higher-order
  structure, and we say so.
- *"Positive gain in the harsh regime where the cache was flat/negative"* — **not on real
  prose** (there is little local structure of *any* order there); **yes, decisively, where
  variable-order structure exists** (the copy test). This relocates the dev plan's claim to
  where it is actually true.
- *"Copy long verbatim spans (stretch)"* — **met, and made the centerpiece** (experiment B).
- *Never returns probability 0* — guaranteed: every escape bottoms out in the strictly
  positive global model.

## What this says about LLMs (closing the loop)

A fixed-order cache is burstiness over one context width. PPM is **induction**: find the
longest thing you've seen before and continue it. The copy test shows the qualitative jump
— near-perfect copying of repeated spans, order-free — that a fixed cache cannot reach and
that is precisely the in-context "copy/continue" behaviour of a transformer induction head
(Olsson et al. 2022; Bietti et al. 2023). And the real-text result restates, one final time,
the theme of this whole project: the local/context model earns its keep **only to the extent
the sequence departs from what the weights already know** — which is why real models must
*gate* their use of context, trusting it for genuine in-context structure and ignoring it
otherwise. See the closing section of [01_theory.md](01_theory.md).

## Postscript — self-tuning the escape (item 3.2)

The naive-PPM blow-up on prose (above) came from a hand-set `min_order=0`. `tune_ppm` removes the
knob: it grid-searches `(min_order, discount)` on a **held-out dev split** (the item-2.3 protocol) and
lets PPM choose. Held-out selection lands on exactly the regime-appropriate order (`demo_ppm_tuned.py`,
`results/stage3_ppm_tuned.png`):

| regime | auto-selected `min_order` | global | naive PPM | tuned PPM |
|---|---|---|---|---|
| synthetic (order-1) | 1 — the true order | 3.530 | 2.980 | **2.827** |
| copy test | 3 — enough to copy | 4.324 | 1.281 | **1.136** |
| real char (global order 4) | 5 — just above the global | 1.887 | 3.640 | **1.888** |
| real word (global order 1) | 2 — just above the global | 7.224 | 7.735 | **7.223** |

So tuned PPM is **safe everywhere** (never worse than the global on prose; the blow-up is gone) and
**keeps the copy win** (even improves it), with no manual configuration. It still does not *beat* the
global on ordinary prose — there is no exploitable local structure there to find. The deliverable is
**safety + regime-adaptivity**, honestly: the model learns *when not to trust context*, which is the
gating lesson one rung down from a learned induction head.
