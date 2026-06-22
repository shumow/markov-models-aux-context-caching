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

## Layout

| Path | What it is |
|---|---|
| `markov_cache.py` | Reusable, text-agnostic core library: synthetic source, `MarkovCounts`, predictive distributions, combiners, prequential `evaluate`. Operates on sequences of integer symbols, so any tokenizer can feed it. |
| `demo_stage1.py` | Stage-1 driver: the three experiments + the 3-panel figure. |
| `results/` | Generated figures (the committed `stage1_results.png` is the reference). |
| `docs/` | Write-ups (read in order). |

## Documentation

- [docs/01_theory.md](docs/01_theory.md) — the theory and the LLM analogy (pedagogical write-up).
- [docs/02_dev_plan.md](docs/02_dev_plan.md) — staged development plan and status.
- [docs/03_tutorial.md](docs/03_tutorial.md) — how to run, read the output, turn the knobs, and feed in your own sequences.

## Project status

**Stage 1 (done):** global+cache on a synthetic source — warm-up curve,
burstiness sweep, cache-order sweep, all reproducing the documented numbers.

**Next up (see [docs/02_dev_plan.md](docs/02_dev_plan.md)):**

1. Stress-test on real tokenized text (character- then word-level). *(immediate next)*
2. Robust global smoothing / back-off for large vocabularies.
3. Adaptive combination weight + a "reliance on context" diagnostic plot.
4. **Interactive GUI demo (Streamlit)** — turn the knobs live; warm-up curve + a symbol-by-symbol streaming view with a "reliance on context" gauge.
5. **PPM / induction predictor** — a variable-order local model (the payoff; mirrors a transformer induction head).

## Design invariants (preserve across future work)

- **Core library stays text-agnostic** — integer symbols in, no tokenizer baked into the model classes.
- **Prequential evaluation only** — the cache never sees a symbol before that symbol has been scored (keeps the LLM analogy honest).
- **One class for both roles** — `MarkovCounts` is the frozen global model *and* the live cache.
