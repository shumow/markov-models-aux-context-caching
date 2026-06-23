# Markov Models with an Auxiliary Context Cache

A minimal, fully-instrumented toy model of the **"parametric memory vs. context
memory"** split that large language models exhibit. A frozen **global** Markov
model (standing in for the weights) is augmented with an online **cache** Markov
model estimated live from the current sequence (standing in for the context
window). Every claim about "context" is turned into a measured number.

```
global Markov model   <->  LLM weights (parametric / long-term knowledge)
fixed-order cache      <->  context window (in-context / short-term adaptation)
combination weight     <->  how much a prediction leans on context vs. priors
cache "warming up"     <->  in-context learning improving with more context
```

This is the from-scratch, no-neural-network version of the global-vs-in-context
decomposition studied in Bietti et al., *Birth of a Transformer* (2023).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 demo_stage1.py
```

The demo prints three blocks of results and writes the figure to
[results/stage1_results.png](results/stage1_results.png). Runtime is a few seconds.

**Interactive demo** — turn the knobs and watch the cache warm up (or fail to):

```bash
streamlit run gui_app.py
```

Sidebar knobs + a live regime indicator, and three tabs: warm-up curve, a
symbol-by-symbol streaming view with a "reliance on context" gauge, and on-demand
sweeps. Selectable approach (global / linear / dirichlet / **ppm**); switch the
streaming source to **repeated passage** and pick `ppm` to watch an induction head
**copy** — its surprise drops to ~0 on the second/third repeat.

## Layout

| Path | What it is |
|---|---|
| `markov_cache.py` | Reusable, text-agnostic core library: synthetic source, `MarkovCounts`, `BackoffModel` (Witten-Bell), `PpmPredictor` (variable-order), predictive distributions, combiners, prequential `evaluate`, the `reliance_curve` diagnostic, and a caller-configurable predictor seam (`make_predictor` / `generate` / `suggest`). Operates on sequences of integer symbols, so any tokenizer can feed it. |
| `demo_stage1.py` | Stage-1 driver (synthetic source): the three experiments + the 3-panel figure. |
| `text_adapter.py` | Thin token↔id adapter (char/word) so real text can feed the core, which stays text-agnostic. |
| `fetch_corpus.py` | Downloads + cleans a public-domain Gutenberg book into `data/` (gitignored) on first use. |
| `demo_stage2_realtext.py` | Stage-2.1 driver: the real-text regime map + figure. |
| `demo_smoothing.py` | Stage-2.2 driver: add-α vs Witten-Bell back-off baseline + figure. |
| `demo_tuning.py` | Stage-2.3 driver: held-out weight tuning + the "reliance on context" diagnostic + figure. |
| `gui_app.py` | Stage-2.4 interactive Streamlit demo: `streamlit run gui_app.py`. |
| `demo_generate.py` | Stage-2.5 driver: text generation + predictive-text suggestion (caller-selectable approach). |
| `demo_ppm.py` | Stage-2.6 driver: PPM vs. fixed cache — synthetic, the copy/induction test, and real text. |
| `demo_ppm_tuned.py` | Stage-3.2 driver: held-out self-tuning of the PPM escape (safe-by-default across regimes). |
| `results/` | Generated figures (committed `*.png` are the references). |
| `docs/` | Write-ups (read in order). |

## Documentation

- [docs/01_theory.md](docs/01_theory.md) — the theory and the LLM analogy (pedagogical write-up).
- [docs/02_dev_plan.md](docs/02_dev_plan.md) — staged development plan and status.
- [docs/03_tutorial.md](docs/03_tutorial.md) — how to run, read the output, turn the knobs, and feed in your own sequences.
- [docs/04_realtext_results.md](docs/04_realtext_results.md) — stage-2.1 regime map: what survives contact with real text (spoiler: not much, and why that motivates PPM).
- [docs/05_ppm_results.md](docs/05_ppm_results.md) — stage-2.6 PPM / induction results: discovers the order, copies verbatim spans to ~0 bits, honest on prose.
- [future-work.md](future-work.md) — deferred improvements (non-blocking).

## Project status

**Stage 1 (done):** global+cache on a synthetic source — warm-up curve,
burstiness sweep, cache-order sweep, all reproducing the documented numbers.

**Stage 2.1 (done):** real-text stress test (`python3 demo_stage2_realtext.py`).
The honest finding — the fixed-order cache is marginal-to-harmful on real prose
(it *hurts* at the stage-1 default weight; ≤0.03 bits even oracle-tuned) — sharpens
the case for PPM. See [docs/04_realtext_results.md](docs/04_realtext_results.md).

**Stage 2.2 (done):** strong global baseline via Witten-Bell back-off
(`python3 demo_smoothing.py`). Global-only improves **+1.26 bits at word level**;
re-measured against it, the cache's gain shrinks — add-α had been flattering it.

**Stage 2.3 (done):** honest held-out weight tuning + the "reliance on context"
diagnostic (`python3 demo_tuning.py`). Tuned weights beat the stage-1 hand-set
values, and the reliance curve **climbs to ~0.86 on the synthetic source but stays
~0.01 on real text** — the model learns to trust context exactly when it pays off.

**Stage 2.4 (done):** interactive Streamlit demo (`streamlit run gui_app.py`) —
knobs + regime indicator, a live warm-up/reliance curve, a symbol-by-symbol
streaming view, and on-demand sweeps. Pure view layer over the core library.

**Stage 2.5 (done):** the library as a stream generator + predictive-text engine
(`python3 demo_generate.py`). A caller-configurable predictor seam
(`make_predictor(model, approach=…)`) drives `generate` (autoregressive sampling)
and `suggest` (top-k next symbols) — char-level text generation and word-level
predictive text — without replacing any of the original Markov code.

**Stage 2.6 (done) — the payoff:** the PPM / induction predictor
(`python3 demo_ppm.py`). `PpmPredictor` is variable-order, plugs in as
`approach="ppm"`, **discovers the right order** without being told, and **copies
verbatim spans to ~0 bits** (a transformer induction head in miniature). On real
prose it is honestly ~neutral — there's little to copy. See
[docs/05_ppm_results.md](docs/05_ppm_results.md) and the theory closing section.

**All planned items are complete.** The roadmap:

1. ~~Stress-test on real tokenized text.~~ ✅
2. ~~Robust global smoothing / back-off for large vocabularies.~~ ✅
3. ~~Adaptive combination weight + a "reliance on context" diagnostic plot.~~ ✅
4. ~~Interactive GUI demo (Streamlit).~~ ✅
5. ~~Stream generator + predictive-text suggestion.~~ ✅
6. ~~PPM / induction predictor.~~ ✅

**Stage 3 (productionizing):**

7. ~~PPM selectable in the GUI + live copy demonstration.~~ ✅
8. ~~Self-tuning PPM escape (held-out, safe-by-default).~~ ✅ (`python3 demo_ppm_tuned.py`)

## Design invariants (preserve across future work)

- **Core library stays text-agnostic** — integer symbols in, no tokenizer baked into the model classes.
- **Prequential evaluation only** — the cache never sees a symbol before that symbol has been scored (keeps the LLM analogy honest).
- **One class for both roles** — `MarkovCounts` is the frozen global model *and* the live cache.
