"""Demo for stage 1. Run: python3 demo_stage1.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from markov_cache import (
    peaky_transition_matrix, make_corpus, MarkovCounts, evaluate,
)

# ----------------------------- configuration ------------------------------- #
# Regime matters: an order-1 cache must SEE each context several times before it
# can estimate that context's local distribution. With V symbols and length L,
# each context appears ~L/V times, so we keep V small and L large enough that
# L/V is comfortably > 10. (When that ratio is tiny the cache is all noise --
# which is itself the lesson that sets up PPM/induction in stage 2.)
V            = 12      # vocabulary size (small => contexts repeat within a doc)
ORDER        = 1       # both global model and (default) cache are order-1 (bigram)
CONC_G       = 0.5     # global transitions: moderately peaky
CONC_D       = 0.1     # document-specific transitions: very peaky (near-deterministic local rules)
PI_CTX       = 0.8     # fraction of steps drawn from the document-specific matrix
N_TRAIN      = 3000    # training documents
N_TEST       = 500     # test documents
DOC_LEN      = 500     # symbols per document  (~42 visits per order-1 context)
LAM          = 0.4     # linear-interpolation weight on the GLOBAL model
DIR_A        = 1.0     # Dirichlet prior strength (pseudo-counts of global prior)

rng = np.random.default_rng(0)
G = peaky_transition_matrix(V, CONC_G, rng)

print("Building corpus and training the global model...")
train = make_corpus(G, PI_CTX, N_TRAIN, DOC_LEN, CONC_D, rng)
test  = make_corpus(G, PI_CTX, N_TEST,  DOC_LEN, CONC_D, rng)
global_model = MarkovCounts(ORDER, V).fit(train)

# A reference point: bits/symbol of the TRUE generative process is unknowable to
# any model (D is fresh per doc), but the uniform baseline is log2(V).
print(f"  uniform baseline = {np.log2(V):.3f} bits/symbol  (V={V})\n")

# ------------------- experiment 1: overall + warm-up curve ----------------- #
print("=== Experiment 1: overall bits/symbol and the cache 'warm-up' curve ===")
runs = {
    "global only":        ("global",    None),
    "global + cache (linear, lam=%.2f)" % LAM:    ("linear",    LAM),
    "global + cache (dirichlet, a=%.1f)" % DIR_A: ("dirichlet", DIR_A),
}
curves = {}
for name, (method, w) in runs.items():
    overall, per_bucket = evaluate(
        test, global_model, cache_order=ORDER, method=method, weight=w, n_buckets=8
    )
    curves[name] = per_bucket
    print(f"  {name:42s}: {overall:6.3f} bits/symbol")

print("\n  bits/symbol by position in document (cache warms up as context fills):")
print("  position bucket:  " + "  ".join(f"{i+1:>5d}" for i in range(8)))
for name, pb in curves.items():
    print(f"  {name[:40]:40s}  " + "  ".join(f"{v:5.2f}" for v in pb))

# ------------------- experiment 2: burstiness sweep ------------------------ #
print("\n=== Experiment 2: cache gain vs. burstiness (pi_ctx) ===")
print("  pi_ctx | global | +cache(dir) | gain (bits)")
sweep_pi, sweep_gain = [], []
for pi in [0.0, 0.2, 0.4, 0.6, 0.8]:
    r2 = np.random.default_rng(100)
    Gp = peaky_transition_matrix(V, CONC_G, r2)
    tr = make_corpus(Gp, pi, 2500, DOC_LEN, CONC_D, r2)
    te = make_corpus(Gp, pi, 400,  DOC_LEN, CONC_D, r2)
    gm = MarkovCounts(ORDER, V).fit(tr)
    g, _ = evaluate(te, gm, cache_order=ORDER, method="global",   weight=None)
    c, _ = evaluate(te, gm, cache_order=ORDER, method="dirichlet", weight=DIR_A)
    sweep_pi.append(pi); sweep_gain.append(g - c)
    print(f"   {pi:4.1f}  | {g:6.3f} | {c:10.3f}  | {g-c:6.3f}")

# ------------------- experiment 3: cache-order sweep ----------------------- #
# Source is order-1, so a unigram (order-0) cache catches only marginal shifts,
# an order-1 cache matches the structure, and order-2 is too sparse on one doc.
print("\n=== Experiment 3: cache gain vs. cache order (source is order-1) ===")
print("  cache order | +cache(dir) bits | gain vs global")
g_base, _ = evaluate(test, global_model, cache_order=ORDER, method="global", weight=None)
order_x, order_gain = [], []
for k in [0, 1, 2, 3]:
    c, _ = evaluate(test, global_model, cache_order=k, method="dirichlet", weight=DIR_A)
    order_x.append(k); order_gain.append(g_base - c)
    print(f"      {k}       |   {c:6.3f}        |   {g_base - c:6.3f}")

# ------------------------------- plots ------------------------------------- #
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].set_title("Cache warm-up:\nbits/symbol vs position in document")
for name, pb in curves.items():
    ax[0].plot(range(1, 9), pb, marker="o", label=name.split(" (")[0])
ax[0].set_xlabel("position bucket (early -> late)")
ax[0].set_ylabel("bits / symbol")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

ax[1].set_title("Cache gain tracks burstiness")
ax[1].plot(sweep_pi, sweep_gain, marker="s", color="C3")
ax[1].set_xlabel("pi_ctx  (fraction of local structure)")
ax[1].set_ylabel("bits/symbol saved by cache")
ax[1].axhline(0, color="k", lw=0.8); ax[1].grid(alpha=0.3)

ax[2].set_title("Matching the order matters\n(source is order-1)")
ax[2].bar([str(k) for k in order_x], order_gain, color="C2")
ax[2].set_xlabel("cache order"); ax[2].set_ylabel("bits/symbol saved")
ax[2].axhline(0, color="k", lw=0.8); ax[2].grid(alpha=0.3, axis="y")

plt.tight_layout()
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "stage1_results.png")
plt.savefig(out_path, dpi=130)
print(f"\nSaved figure -> {out_path}")
