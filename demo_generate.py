"""Stage 2.5 — the library as a stream generator and predictive-text engine.

Everything here uses the SAME core models as the scoring demos; the only new
ingredient is the caller-configurable `Predictor` seam plus `generate` / `suggest`.
Nothing in MarkovCounts / BackoffModel / evaluate changed.

  1. Text generation (char level): build a predictor, pick the APPROACH
     (global vs. +cache) at the call site, and autoregressively sample text.
  2. Predictive-text suggestion (word level): top-k next words for a prompt --
     the kind of thing a phone keyboard does.

Run: python3 demo_generate.py
"""
import numpy as np

from markov_cache import BackoffModel, make_predictor, generate, suggest
from text_adapter import encode_text, to_documents
from fetch_corpus import ensure_corpus

SEED = 7
CHAR_ORDER = 4     # global char model order (trigram+ gives locally English text)
WORD_ORDER = 1     # global word model order (bigram -> condition on the last word)


def encode_known(adapter, tokens):
    """Encode only tokens in the vocabulary (drop OOV so prompts never crash)."""
    return [adapter.stoi[t] for t in tokens if t in adapter.stoi]


print("Loading corpus and fitting char + word global models...")
text = open(ensure_corpus("pride_and_prejudice"), encoding="utf-8").read()

# ---- char-level global model (for generation) ----------------------------- #
cadapt, cids, _ = encode_text(text, "char")
cmodel = BackoffModel(CHAR_ORDER, cadapt.V).fit(to_documents(cids, 1000))

# ---- word-level global model (for suggestion) ----------------------------- #
wadapt, wids, _ = encode_text(text, "word")
wmodel = BackoffModel(WORD_ORDER, wadapt.V).fit(to_documents(wids, 1000))
print(f"  char model: V={cadapt.V}, order={CHAR_ORDER}   "
      f"word model: V={wadapt.V}, order={WORD_ORDER}\n")

# =========================================================================== #
# 1. Text generation -- the caller selects the approach
# =========================================================================== #
print("=== 1. Char-level text generation (prompt -> 300 sampled chars) ===")
prompt_txt = "It is a truth universally "
prompt_ids = encode_known(cadapt, list(prompt_txt))

for approach in ["global", "dirichlet"]:
    pred = make_predictor(cmodel, approach=approach, cache_order=CHAR_ORDER, weight=1.0)
    rng = np.random.default_rng(SEED)                 # same seed => compare approaches fairly
    out_ids = generate(pred, length=300, rng=rng, prompt=prompt_ids)
    out_txt = "".join(cadapt.decode(out_ids))
    label = "global only" if approach == "global" else "global + cache (dirichlet)"
    print(f"\n--- approach = {approach}  ({label}) ---")
    print(out_txt)

print("\n  (Same model and seed; only the caller's `approach` differs. The cache "
      "biases\n   generation toward locally repeated patterns -- visible burstiness.)")

# =========================================================================== #
# 2. Predictive-text suggestion -- top-k next words
# =========================================================================== #
print("\n=== 2. Word-level predictive-text suggestion (top-5 next words) ===")
pred_w = make_predictor(wmodel, approach="global")    # suggest from the global LM
for prompt in ["i am very", "she could not", "it is a", "my dear"]:
    hist = encode_known(wadapt, prompt.split())
    sugg = suggest(pred_w, hist, k=5)
    shown = "   ".join(f"{wadapt.itos[i]!r} ({p:.2f})" for i, p in sugg)
    print(f"  {prompt!r:22s} -> {shown}")

# quick validity check (checklist): suggestions descending, probabilities valid
probs = [p for _, p in suggest(pred_w, encode_known(wadapt, ["my", "dear"]), k=5)]
assert probs == sorted(probs, reverse=True) and all(0 < p <= 1 for p in probs)
print("\n  (suggest() returns a descending, valid top-k; generate() is reproducible "
      "under a fixed seed.)")
