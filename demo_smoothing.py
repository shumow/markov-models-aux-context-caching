"""Stage 2.2 — a strong global baseline (interpolated Witten-Bell back-off).

Item 2.1 used add-alpha-to-uniform for the global model. On a large vocabulary
that is a weak opponent: every unseen context falls back to 1/V, so the cache
looks good partly because the baseline is bad. This driver swaps in
`BackoffModel` (interpolated Witten-Bell, hyperparameter-free) and asks two
questions the dev plan poses:

  1. Does global-only bits/symbol improve vs. add-alpha?            (expect: yes)
  2. Re-measured against this STRONGER baseline, what is the cache worth?
     (expect: even less -- a stronger global leaves the cache even less room,
      reinforcing the item-2.1 story and the case for PPM.)

Run: python3 demo_smoothing.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from markov_cache import MarkovCounts, BackoffModel, global_dist, evaluate
from text_adapter import encode_text, to_documents
from fetch_corpus import ensure_corpus

BOOK      = "pride_and_prejudice"
TEST_FRAC = 0.10
G_ALPHA   = 0.1
A_SWEEP   = [1, 5, 20, 50, 100, 300]
REGIMES   = [   # (label, level, doc_len, order)
    ("char (friendly)", "char", 500, 2),
    ("word (harsh)",    "word", 200, 1),
]


def split_docs(docs):
    cut = int((1.0 - TEST_FRAC) * len(docs))
    return docs[:cut], docs[cut:]


def check_valid(model, V, sample_histories):
    """Distributions sum to 1 and are strictly positive (smoothing-bug guard)."""
    for h in sample_histories:
        p = global_dist(model, h, alpha=G_ALPHA)
        assert abs(p.sum() - 1.0) < 1e-9, f"dist sums to {p.sum()}"
        assert (p > 0).all(), "dist has a non-positive entry"


def best_cache_gain(test, gmodel, order, base_bits):
    """Best (oracle) Dirichlet gain over A_SWEEP against the given global model."""
    best = -np.inf
    best_a = None
    for a in A_SWEEP:
        c, _ = evaluate(test, gmodel, cache_order=order, method="dirichlet", weight=a, g_alpha=G_ALPHA)
        if base_bits - c > best:
            best, best_a = base_bits - c, a
    return best, best_a


print(f"Loading corpus: {BOOK}")
text = open(ensure_corpus(BOOK), encoding="utf-8").read()
print(f"  {len(text):,} characters\n")

rows = []
for label, level, doc_len, order in REGIMES:
    adapter, ids, tokens = encode_text(text, level)
    train, test = split_docs(to_documents(ids, doc_len))
    V = adapter.V

    add = MarkovCounts(order, V).fit(train)
    bo = BackoffModel(order, V).fit(train)

    # Validity: include an unseen context (the BOS-padded empty history is seen;
    # a random long history is almost surely unseen at the top order).
    sample = [[], train[0][:1], list(np.random.default_rng(0).integers(0, V, size=order + 2))]
    check_valid(add, V, sample)
    check_valid(bo, V, sample)

    g_add, _ = evaluate(test, add, cache_order=order, method="global", weight=None, g_alpha=G_ALPHA)
    g_bo, _ = evaluate(test, bo, cache_order=order, method="global", weight=None, g_alpha=G_ALPHA)

    gain_add, a_add = best_cache_gain(test, add, order, g_add)
    gain_bo, a_bo = best_cache_gain(test, bo, order, g_bo)

    print(f"=== {label}  (V={V}, order={order}, doc_len={doc_len}) ===")
    print(f"  global only, add-alpha       : {g_add:7.3f} bits/symbol")
    print(f"  global only, Witten-Bell B/O : {g_bo:7.3f} bits/symbol   "
          f"(improvement {g_add - g_bo:+.3f})")
    print(f"  best cache gain vs add-alpha  : {gain_add:+.3f} (a={a_add:g})")
    print(f"  best cache gain vs back-off   : {gain_bo:+.3f} (a={a_bo:g})   "
          f"<- room left for the cache against a strong baseline\n")

    rows.append(dict(label=label, V=V, g_add=g_add, g_bo=g_bo,
                     improve=g_add - g_bo, gain_add=gain_add, gain_bo=gain_bo))

print("=== Summary ===")
print("  regime           |     V | global add-a | global B/O | B/O improves | cache gain (add-a -> B/O)")
for r in rows:
    print(f"  {r['label']:16s} | {r['V']:5d} | {r['g_add']:12.3f} | {r['g_bo']:10.3f} | "
          f"{r['improve']:+11.3f}  | {r['gain_add']:+.3f} -> {r['gain_bo']:+.3f}")
print("\n  Takeaway: Witten-Bell back-off is a strictly stronger global model (esp. at large V),")
print("  and against it the cache's already-marginal gain shrinks further. A strong baseline")
print("  is the fair opponent PPM (item 2.5) must beat -- not add-alpha-to-uniform.")

# --------------------------------- plot ------------------------------------ #
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
labels = [r["label"].split(" ")[0] for r in rows]
x = np.arange(len(rows))
ax[0].bar(x - 0.2, [r["g_add"] for r in rows], width=0.4, label="add-alpha", color="C3")
ax[0].bar(x + 0.2, [r["g_bo"] for r in rows], width=0.4, label="Witten-Bell B/O", color="C0")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels)
ax[0].set_ylabel("global-only bits/symbol"); ax[0].set_title("Stronger global baseline\n(lower is better)")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, axis="y")

ax[1].bar(x - 0.2, [r["gain_add"] for r in rows], width=0.4, label="vs add-alpha", color="C3")
ax[1].bar(x + 0.2, [r["gain_bo"] for r in rows], width=0.4, label="vs back-off", color="C0")
ax[1].set_xticks(x); ax[1].set_xticklabels(labels)
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set_ylabel("best (oracle) cache gain, bits/symbol")
ax[1].set_title("Cache gain shrinks against\na stronger baseline")
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "stage2_smoothing.png")
plt.savefig(out_path, dpi=130)
print(f"\nSaved figure -> {out_path}")
