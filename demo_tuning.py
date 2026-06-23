"""Stage 2.3 — honest weight tuning + the 'reliance on context' diagnostic.

Two things the dev plan asks for:

  1. TUNE the combination weight on HELD-OUT data, not by hand and not on the test
     set. Stage 1 hand-set lambda=0.4 / a=1; item 2.1 reported an *oracle* `a` chosen
     on the test set. Here we carve a dev split out of the training data, grid-search
     the weight there, refit the global model on all training data, and only then
     touch the test set. This is the honest protocol.

  2. The RELIANCE diagnostic: the effective cache weight n_c/(n_c+a) per position --
     "how much is the model trusting its context right now." Plotting it makes the
     in-context-learning story literal, and contrasts beautifully between the
     synthetic source (reliance climbs toward 1) and real text (it stays near 0 --
     the tuned model learns to barely trust a cache that has nothing to offer).

Run: python3 demo_tuning.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from markov_cache import (
    peaky_transition_matrix, make_corpus, MarkovCounts, BackoffModel,
    evaluate, reliance_curve,
)
from text_adapter import encode_text, to_documents
from fetch_corpus import ensure_corpus

A_GRID   = [0.5, 1, 2, 5, 10, 20, 50, 100, 200]
LAM_GRID = [round(x, 2) for x in np.linspace(0.1, 0.9, 9)]
DEV_FRAC = 0.15          # carved out of the training docs for tuning


def dev_split(train_docs):
    cut = int((1.0 - DEV_FRAC) * len(train_docs))
    return train_docs[:cut], train_docs[cut:]


def tune(dev, gmodel, order, method, grid):
    """Grid-search the combination weight on the dev set. Returns (best_w, dev_bits, table)."""
    table = []
    for w in grid:
        b, _ = evaluate(dev, gmodel, cache_order=order, method=method, weight=w)
        table.append((w, b))
    best_w, best_b = min(table, key=lambda r: r[1])
    return best_w, best_b, table


# ======================================================================== #
# Part A — synthetic source (the stage-1 regime: tuning should match/beat
# the hand-set values, and reliance should climb as context fills).
# ======================================================================== #
print("=== Part A: synthetic source (stage-1 regime) ===")
V, ORDER = 12, 1
rng = np.random.default_rng(0)
G = peaky_transition_matrix(V, 0.5, rng)
train = make_corpus(G, 0.8, 1800, 400, 0.1, rng)
test  = make_corpus(G, 0.8,  300, 400, 0.1, rng)
tr2, dev = dev_split(train)

gm_dev  = MarkovCounts(ORDER, V).fit(tr2)      # for tuning (dev is held out of this)
a_star, a_devbits, a_table = tune(dev, gm_dev, ORDER, "dirichlet", A_GRID)
lam_star, lam_devbits, _   = tune(dev, gm_dev, ORDER, "linear",    LAM_GRID)

gm = MarkovCounts(ORDER, V).fit(train)         # refit on ALL training data for test
g,      _ = evaluate(test, gm, cache_order=ORDER, method="global",    weight=None)
dir_hs, _ = evaluate(test, gm, cache_order=ORDER, method="dirichlet", weight=1.0)     # hand-set
dir_tn, _ = evaluate(test, gm, cache_order=ORDER, method="dirichlet", weight=a_star)
lin_hs, _ = evaluate(test, gm, cache_order=ORDER, method="linear",    weight=0.4)     # hand-set
lin_tn, _ = evaluate(test, gm, cache_order=ORDER, method="linear",    weight=lam_star)

print(f"  tuned on dev: dirichlet a*={a_star:g}  (hand-set was a=1)")
print(f"                linear   lam*={lam_star:g}  (hand-set was lam=0.4)")
print(f"  test bits/symbol:")
print(f"    global only           : {g:6.3f}")
print(f"    dirichlet  hand-set a=1: {dir_hs:6.3f}   tuned a={a_star:g}: {dir_tn:6.3f}  "
      f"({'beats' if dir_tn <= dir_hs + 1e-6 else 'WORSE than'} hand-set)")
print(f"    linear  hand-set l=0.4 : {lin_hs:6.3f}   tuned l={lam_star:g}: {lin_tn:6.3f}  "
      f"({'beats' if lin_tn <= lin_hs + 1e-6 else 'WORSE than'} hand-set)")

_, _, rel_syn = reliance_curve(test, gm, cache_order=ORDER, a=a_star)
print(f"  reliance on context by position (a={a_star:g}): "
      + "  ".join(f"{v:.2f}" for v in rel_syn))

# ======================================================================== #
# Part B — real text (word-level, strong back-off global from item 2.2).
# Honest held-out `a` replaces the oracle-on-test `a` used in item 2.1.
# ======================================================================== #
print("\n=== Part B: real text (word-level, Witten-Bell global) ===")
text = open(ensure_corpus("pride_and_prejudice"), encoding="utf-8").read()
adapter, ids, _ = encode_text(text, "word")
Vr, ORDER_R = adapter.V, 1
train_r, test_r = (lambda d: (d[:int(0.9 * len(d))], d[int(0.9 * len(d)):]))(to_documents(ids, 200))
tr2_r, dev_r = dev_split(train_r)

gm_dev_r = BackoffModel(ORDER_R, Vr).fit(tr2_r)
a_star_r, _, a_table_r = tune(dev_r, gm_dev_r, ORDER_R, "dirichlet", A_GRID)

gm_r = BackoffModel(ORDER_R, Vr).fit(train_r)
g_r,  _ = evaluate(test_r, gm_r, cache_order=ORDER_R, method="global",    weight=None)
d_r,  _ = evaluate(test_r, gm_r, cache_order=ORDER_R, method="dirichlet", weight=a_star_r)
print(f"  held-out tuned a*={a_star_r:g}  (item 2.1 used an oracle a=50 chosen on TEST)")
print(f"  test bits/symbol: global {g_r:.3f} | +cache {d_r:.3f} | honest gain {g_r - d_r:+.3f}")

_, _, rel_rt = reliance_curve(test_r, gm_r, cache_order=ORDER_R, a=a_star_r)
print(f"  reliance on context by position (a={a_star_r:g}): "
      + "  ".join(f"{v:.2f}" for v in rel_rt))
print("\n  Contrast: synthetic reliance climbs (context genuinely helps), real-text")
print("  reliance stays near zero -- tuning LEARNS to distrust a cache with nothing to add.")

# --------------------------------- plots ----------------------------------- #
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
xb = range(1, 9)

ax[0].set_title("Reliance on context vs. position\n(effective cache weight)")
ax[0].plot(xb, rel_syn, marker="o", label=f"synthetic (a={a_star:g})")
ax[0].plot(xb, rel_rt, marker="o", label=f"real text (a={a_star_r:g})")
ax[0].set_ylim(-0.02, 1.0)
ax[0].set_xlabel("position bucket (early -> late)")
ax[0].set_ylabel("n_c / (n_c + a)")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

ax[1].set_title("Tuning the weight on dev\n(synthetic, Dirichlet a)")
ax[1].plot([w for w, _ in a_table], [b for _, b in a_table], marker="s")
ax[1].axvline(a_star, color="C2", ls="--", label=f"chosen a*={a_star:g}")
ax[1].axvline(1.0, color="C3", ls=":", label="hand-set a=1")
ax[1].set_xscale("log"); ax[1].set_xlabel("Dirichlet a")
ax[1].set_ylabel("dev bits/symbol")
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)

ax[2].set_title("Tuned matches/beats hand-set\n(synthetic test bits)")
bars = ["global", "dir\nhand-set", "dir\ntuned", "lin\nhand-set", "lin\ntuned"]
vals = [g, dir_hs, dir_tn, lin_hs, lin_tn]
ax[2].bar(bars, vals, color=["gray", "C3", "C2", "C3", "C2"])
ax[2].set_ylabel("test bits/symbol"); ax[2].grid(alpha=0.3, axis="y")
ax[2].set_ylim(min(vals) - 0.1, max(vals) + 0.1)

plt.tight_layout()
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "stage2_tuning.png")
plt.savefig(out_path, dpi=130)
print(f"\nSaved figure -> {out_path}")
