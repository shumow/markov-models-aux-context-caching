# Future work

A running list of deferred improvements. Nothing here blocks current functionality;
every demo runs and reproduces today.

## Speed up `demo_ppm_tuned.py` (self-tuning PPM)

**Context.** `tune_ppm` grid-searches the PPM escape `(min_order, discount)` on a
held-out dev split (item 3.2). On the real-text regimes the dev split is large and
each grid point runs a full `evaluate_predictor` pass — PPM with several online
count levels over thousands of symbols — so `demo_ppm_tuned.py` takes ~1.5 min end
to end. It is functionally correct; it is just slow for an interactive demo.

**Options (cheapest first).**

- **Shrink the grid.** `tune_ppm` defaults to `min_orders=(0..5) × discounts=(0.6, 0.8)`
  = 12 points. A coarser `discounts=(0.75,)` plus `min_orders` capped near the global
  model's order would roughly halve the work with no change to the selected config.
- **Cap the dev set.** Selection is robust to dev size; subsample the dev split to
  ~40–60 documents before the grid search.
- **Cache the global fits.** The two `BackoffModel` fits per real-text regime (one on
  the dev-train split, one on the full train split) dominate the runtime. Memoize by
  `(level, order, split)` so re-runs are instant.
- **Early-stop the `min_order` scan.** Once dev bits/symbol stop improving as
  `min_order` increases, break — the curve is unimodal in practice.

**Acceptance.** `demo_ppm_tuned.py` runs in well under ~30 s and still selects the same
`min_order` per regime (synthetic→1, copy→3, char→5, word→2); the result is robust to
these speedups.
