"""Stage 2.6 — PPM / induction predictor (the payoff).

PpmPredictor is a variable-order local model built online from the current
sequence, escaping (absolute discounting) down to the global model. It plugs into
the item-2.5 seam as approach="ppm", so it is scored by the same
`evaluate_predictor` loop as every other approach -- the original fixed-order cache
code is untouched.

Three experiments, reported honestly:

  A. Synthetic order-1 source. PPM is order-free and untuned. A fixed cache must
     PICK an order; PPM beats every mis-specified order and comes within a small
     margin of the oracle-perfect one -- it discovers the right effective order.
     (It cannot *beat* a correctly-specified, oracle-tuned cache on a source that
     exactly matches the cache's assumptions: probing higher orders that hold no
     signal costs a little. That cost becomes a huge win the moment real long-range
     structure exists -- experiment B.)

  B. INDUCTION / copy test (the centerpiece). A random passage repeated R times.
     Only matching LONG suffixes can copy the repeats. A fixed order-1 cache fails;
     a fixed order-3 cache works *if you knew to pick 3*; PPM copies to ~0 bits,
     order-free -- 'saw A B ... now see A -> predict B', a transformer induction head.

  C. Real text. With min_order set near the (strong Witten-Bell) global's order, PPM
     adds only long-range matches and is ~neutral; the naive min_order=0 PPM HURTS,
     because re-estimating low orders from one short document just fights a global
     that already knows them (the item-2.1 lesson). Real prose has little within-doc
     verbatim recurrence, so -- like the fixed cache -- PPM finds little to exploit.

Run: python3 demo_ppm.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from markov_cache import (
    peaky_transition_matrix, make_corpus, MarkovCounts, BackoffModel,
    evaluate, evaluate_predictor, make_predictor,
)
from text_adapter import encode_text, to_documents
from fetch_corpus import ensure_corpus

A_GRID = [1, 2, 5, 10, 20, 50]


def cache_at_order(test, gmodel, k):
    """Oracle-tuned fixed cache at a SPECIFIC order k (min bits over a)."""
    return min(evaluate(test, gmodel, cache_order=k, method="dirichlet", weight=a)[0]
               for a in A_GRID)


# =========================================================================== #
# A. Synthetic order-1 source -- PPM discovers the order
# =========================================================================== #
print("=== A. Synthetic order-1 source (PPM order-free & untuned) ===")
rng = np.random.default_rng(0)
V = 12
G = peaky_transition_matrix(V, 0.5, rng)
train = make_corpus(G, 0.8, 1800, 400, 0.1, rng)
test = make_corpus(G, 0.8, 300, 400, 0.1, rng)
gm = MarkovCounts(1, V).fit(train)

g_syn, _ = evaluate(test, gm, cache_order=1, method="global", weight=None)
orders = [0, 1, 2, 3]
cache_by_order = [cache_at_order(test, gm, k) for k in orders]
ppm_syn, _ = evaluate_predictor(test, make_predictor(gm, approach="ppm", cache_order=5))
best_k = orders[int(np.argmin(cache_by_order))]
print(f"  global only                         : {g_syn:.3f} bits/symbol")
print("  fixed cache by order (oracle a):  " + "  ".join(f"o{k}={c:.3f}" for k, c in zip(orders, cache_by_order)))
print(f"  PPM (order-free, max=5, untuned)    : {ppm_syn:.3f}")
print(f"  -> PPM beats every fixed order except the oracle-perfect order-{best_k} "
      f"(within {ppm_syn - min(cache_by_order):+.3f}), and was never told the order.")

# =========================================================================== #
# B. Induction / copy test  (the centerpiece)
# =========================================================================== #
print("\n=== B. Induction / copy test (a random passage repeated R times) ===")
Vc, Lp, R = 20, 100, 4
rc = np.random.default_rng(123)
copy_docs = [(rc.integers(0, Vc, size=Lp).tolist() * R) for _ in range(150)]
gtrain = [rc.integers(0, Vc, size=Lp * R).tolist() for _ in range(300)]   # unrelated -> ~uniform
gmc = BackoffModel(1, Vc).fit(gtrain)

methods = [
    ("global",           make_predictor(gmc, approach="global")),
    ("cache order-1",    make_predictor(gmc, approach="dirichlet", cache_order=1, weight=2.0)),
    ("cache order-3",    make_predictor(gmc, approach="dirichlet", cache_order=3, weight=2.0)),
    ("PPM (order-free)", make_predictor(gmc, approach="ppm", cache_order=8)),
]
print(f"  uniform baseline = {np.log2(Vc):.2f} bits;  bits/symbol by COPY (1..{R}):")
copy_curves = {}
for label, pred in methods:
    overall, per_copy = evaluate_predictor(copy_docs, pred, n_buckets=R)
    copy_curves[label] = per_copy
    print(f"  {label:18s} overall {overall:5.2f} | per copy: " + "  ".join(f"{v:4.2f}" for v in per_copy))
print("  -> global & order-1 cache stay near uniform; order-3 cache works only because we PICKED 3;")
print("     PPM copies to ~0 bits by the 3rd repeat, order-free, and wins overall.")

# =========================================================================== #
# C. Real text -- min_order keeps PPM to long-range matches
# =========================================================================== #
print("\n=== C. Real text (strong Witten-Bell global; PPM adds long-range only) ===")
text = open(ensure_corpus("pride_and_prejudice"), encoding="utf-8").read()
real_rows = []
for level, doc_len, g_order, fixed_orders, ppm_max in [
        ("char", 500, 4, [1, 2, 3], 8),
        ("word", 200, 1, [0, 1],    5)]:
    adapter, ids, _ = encode_text(text, level)
    docs = to_documents(ids, doc_len)
    cut = int(0.9 * len(docs)); tr, te = docs[:cut], docs[cut:]
    gmodel = BackoffModel(g_order, adapter.V).fit(tr)
    g, _ = evaluate(te, gmodel, cache_order=1, method="global", weight=None)
    bc = min(cache_at_order(te, gmodel, k) for k in fixed_orders)
    ppm_naive, _ = evaluate_predictor(te, make_predictor(gmodel, approach="ppm", cache_order=ppm_max))
    ppm_long, _ = evaluate_predictor(te, make_predictor(
        gmodel, approach="ppm", cache_order=ppm_max, ppm_min_order=g_order + 1))
    real_rows.append((level, adapter.V, g, bc, ppm_naive, ppm_long))
    print(f"  {level:4s} (V={adapter.V:5d}) | global {g:6.3f} | best cache {bc:6.3f} | "
          f"PPM naive {ppm_naive:6.3f} | PPM long-range {ppm_long:6.3f}")
print("  -> naive PPM fights the strong global and loses; long-range PPM is ~neutral. Real prose")
print("     has little within-doc verbatim recurrence, so (like the cache) PPM finds little here.")

# --------------------------------- plots ----------------------------------- #
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

labels_a = [f"cache o{k}" for k in orders] + ["PPM\n(order-free)"]
vals_a = cache_by_order + [ppm_syn]
colors_a = ["C3"] * len(orders) + ["C2"]
ax[0].bar(labels_a, vals_a, color=colors_a)
ax[0].axhline(g_syn, color="k", lw=0.8, ls=":", label="global only")
ax[0].set_title("A. Synthetic order-1:\nPPM ~ best order, no tuning")
ax[0].set_ylabel("bits/symbol"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, axis="y")
ax[0].set_ylim(min(vals_a) - 0.15, g_syn + 0.1)

ax[1].set_title("B. Induction / copy test:\nbits/symbol per verbatim copy")
for label, curve in copy_curves.items():
    ax[1].plot(range(1, R + 1), curve, marker="o", label=label)
ax[1].axhline(np.log2(Vc), color="k", lw=0.6, ls=":")
ax[1].set_xlabel("copy #"); ax[1].set_ylabel("bits/symbol")
ax[1].set_xticks(range(1, R + 1)); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)

x = np.arange(len(real_rows))
ax[2].bar(x - 0.3, [r[2] for r in real_rows], width=0.2, label="global", color="gray")
ax[2].bar(x - 0.1, [r[3] for r in real_rows], width=0.2, label="best cache", color="C3")
ax[2].bar(x + 0.1, [r[4] for r in real_rows], width=0.2, label="PPM naive", color="C1")
ax[2].bar(x + 0.3, [r[5] for r in real_rows], width=0.2, label="PPM long-range", color="C2")
ax[2].set_xticks(x); ax[2].set_xticklabels([r[0] for r in real_rows])
ax[2].set_title("C. Real text:\nnaive PPM hurts, long-range ~neutral")
ax[2].set_ylabel("bits/symbol"); ax[2].legend(fontsize=7); ax[2].grid(alpha=0.3, axis="y")

plt.tight_layout()
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "stage2_ppm.png")
plt.savefig(out_path, dpi=130)
print(f"\nSaved figure -> {out_path}")
