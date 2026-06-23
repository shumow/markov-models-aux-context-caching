"""Stage 3.2 — self-tuning PPM escape (safe by default).

Naive PPM (min_order=0) over-trusts weak within-document low-order counts against a
strong global model and blows up on real prose; a long-range PPM is safe but had to
be hand-configured. `tune_ppm` removes the knob: it grid-searches the escape
(min_order, discount) on a HELD-OUT dev split -- the honest protocol from item 2.3 --
and lets PPM pick a regime-appropriate configuration automatically.

It auto-selects:
  * the COPY test            -> min_order ~ 0  (keep full copy power)
  * real prose (char/word)   -> min_order ~ global order (neutral, no blow-up)
  * the synthetic source     -> a low min_order

Honest framing: tuned PPM is *safe* (never worse than the global on prose) and
*keeps the copy win*. It does NOT manufacture a gain on ordinary prose -- there is
little exploitable local structure there (the item-2.1 finding). Safety +
regime-adaptivity is the deliverable.

Run: python3 demo_ppm_tuned.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from markov_cache import (
    peaky_transition_matrix, make_corpus, MarkovCounts, BackoffModel,
    evaluate_predictor, make_predictor, tune_ppm,
)
from text_adapter import encode_text, to_documents
from fetch_corpus import ensure_corpus


def run(name, g_dev, dev, g_full, test, max_order):
    """Tune the escape on dev (held out), then compare on test. Honest protocol."""
    kw, _, _ = tune_ppm(dev, g_dev, max_order=max_order)
    g, _ = evaluate_predictor(test, make_predictor(g_full, approach="global"))
    naive, _ = evaluate_predictor(test, make_predictor(
        g_full, approach="ppm", cache_order=max_order, ppm_min_order=0))
    tuned, _ = evaluate_predictor(test, make_predictor(g_full, **kw))
    print(f"  {name:16s} | auto min_order={kw['ppm_min_order']}, d={kw['ppm_discount']} | "
          f"global {g:7.3f} | naive PPM {naive:7.3f} | tuned PPM {tuned:7.3f}")
    return dict(name=name, sel=kw, g=g, naive=naive, tuned=tuned)


print("=== Self-tuning PPM escape (held-out selection) ===")
rows = []

# --- synthetic order-1 ----------------------------------------------------- #
rng = np.random.default_rng(0)
V = 12
G = peaky_transition_matrix(V, 0.5, rng)
train = make_corpus(G, 0.8, 1800, 400, 0.1, rng)
test = make_corpus(G, 0.8, 300, 400, 0.1, rng)
c = int(0.85 * len(train)); tr2, dev = train[:c], train[c:]
rows.append(run("synthetic (o1)",
                MarkovCounts(1, V).fit(tr2), dev,
                MarkovCounts(1, V).fit(train), test, 5))

# --- copy / induction (global ~uniform; dev & test are repeated passages) --- #
Vc, Lp, R = 20, 100, 4
rc = np.random.default_rng(123)
def copy_docs(n): return [(rc.integers(0, Vc, size=Lp).tolist() * R) for _ in range(n)]
gmc = BackoffModel(1, Vc).fit([rc.integers(0, Vc, size=Lp * R).tolist() for _ in range(300)])
rows.append(run("copy test", gmc, copy_docs(60), gmc, copy_docs(120), 8))

# --- real text ------------------------------------------------------------- #
text = open(ensure_corpus("pride_and_prejudice"), encoding="utf-8").read()
for level, doc_len, g_order, ppm_max in [("char", 500, 4, 6), ("word", 200, 1, 5)]:
    adapter, ids, _ = encode_text(text, level)
    docs = to_documents(ids, doc_len)
    c = int(0.9 * len(docs)); tr, te = docs[:c], docs[c:]
    c2 = int(0.85 * len(tr)); tr2, dev = tr[:c2], tr[c2:]
    rows.append(run("real " + level,
                    BackoffModel(g_order, adapter.V).fit(tr2), dev,
                    BackoffModel(g_order, adapter.V).fit(tr), te, ppm_max))

print("\n  Takeaway: held-out tuning auto-picks min_order ~0 where copying pays and ~the global's")
print("  order on prose -- so tuned PPM keeps the copy win AND never blows up on real text, with no")
print("  hand-set knob. It does not beat the global on prose (no structure to exploit): safe, not magic.")

# --------------------------------- plot ------------------------------------ #
fig, ax = plt.subplots(figsize=(10, 4.4))
x = np.arange(len(rows)); w = 0.27
ax.bar(x - w, [1.0] * len(rows), w, label="global", color="gray")
ax.bar(x, [min(r["naive"] / r["g"], 3.0) for r in rows], w, label="naive PPM", color="C1")
ax.bar(x + w, [r["tuned"] / r["g"] for r in rows], w, label="tuned PPM", color="C2")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
for i, r in enumerate(rows):
    ax.annotate(f"min={r['sel']['ppm_min_order']}", (x[i] + w, r["tuned"] / r["g"]),
                ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([r["name"] for r in rows])
ax.set_ylabel("bits/symbol  (ratio to global; lower is better)")
ax.set_title("Self-tuning PPM: naive blows up on prose, tuned is safe everywhere\n"
             "(annotated with the auto-selected min_order; naive bar capped at 3×)")
ax.legend(); ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "stage3_ppm_tuned.png")
plt.savefig(out_path, dpi=130)
print(f"\nSaved figure -> {out_path}")
