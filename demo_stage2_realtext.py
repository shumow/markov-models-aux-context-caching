"""Stage 2.1 — stress-test the cache on REAL tokenized text.

Stage 1 lived in a friendly synthetic regime (small V, long documents, strong
per-document structure) where the cache saved ~1 bit/symbol. Real text is the
opposite, and the honest result is sobering: on ordinary prose the fixed-order
cache barely helps, and with the stage-1 default weight it actively *hurts*.

Two tokenizations span the two regimes from the dev plan:
  char-level  : small V, contexts repeat            -> the FRIENDLY regime
  word-level  : large V, contexts sparse            -> the HARSH regime

Three experiments, mapped from stage 1:
  exp 1  warm-up curve     bits/symbol vs position (does the cache "warm up"?)
  exp 2  TRUST sweep       gain vs Dirichlet `a`. We cannot dial burstiness in real
                           text the way `pi_ctx` did, so instead we dial how much we
                           trust the cache. This exposes the key real-text fact:
                           the gain is dominated by `a`, not by the data.
  exp 3  order sweep       gain vs cache order (char-level).

Why the cache underperforms here, and why it motivates PPM (dev-plan item 2.5):
a fixed-order cache only captures "repeat this exact k-gram," which random prose
windows rarely do, while a strong global English model already knows the rest.
The recurrence that *does* exist in text (names, phrases) is variable-length --
exactly what PPM / an induction head captures and a fixed-order cache cannot.

Run: python3 demo_stage2_realtext.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from markov_cache import MarkovCounts, evaluate
from text_adapter import encode_text, to_documents
from fetch_corpus import ensure_corpus

# ----------------------------- configuration ------------------------------- #
BOOK        = "pride_and_prejudice"
TEST_FRAC   = 0.10     # last 10% of documents held out for evaluation
G_ALPHA     = 0.1      # add-alpha global model (weak on large V; see dev-plan 2.2)
A_SWEEP     = [1, 5, 20, 50, 100, 300]   # Dirichlet prior strengths to probe
DEFAULT_A   = 1.0      # the stage-1 default, shown as the "out of the box" number

# Per-regime knobs. Char docs are long (contexts repeat); word docs are short.
CHAR_DOC_LEN, CHAR_ORDER = 500, 2     # trigram global + cache on characters
WORD_DOC_LEN, WORD_ORDER = 200, 1     # bigram global on words (already sparse)


def split_docs(docs):
    cut = int((1.0 - TEST_FRAC) * len(docs))
    return docs[:cut], docs[cut:]


def run_regime(text, level, doc_len, order):
    """Fit the global model; sweep the Dirichlet weight `a`; return everything."""
    adapter, ids, tokens = encode_text(text, level)
    assert adapter.roundtrip_ok(tokens), "adapter round-trip failed"   # checklist item
    train, test = split_docs(to_documents(ids, doc_len))
    gm = MarkovCounts(order, adapter.V).fit(train)

    g, curve_g = evaluate(test, gm, cache_order=order, method="global", weight=None, g_alpha=G_ALPHA)

    sweep = []   # (a, cache_bits, gain)
    for a in A_SWEEP:
        c, _ = evaluate(test, gm, cache_order=order, method="dirichlet", weight=a, g_alpha=G_ALPHA)
        sweep.append((a, c, g - c))
    best_a, best_c, best_gain = max(sweep, key=lambda r: r[2])
    # Warm-up curves: default weight (hurts) vs oracle-best weight (~flat).
    _, curve_def = evaluate(test, gm, cache_order=order, method="dirichlet", weight=DEFAULT_A, g_alpha=G_ALPHA)
    _, curve_best = evaluate(test, gm, cache_order=order, method="dirichlet", weight=best_a, g_alpha=G_ALPHA)
    gain_default = next(gn for a, _, gn in sweep if a == DEFAULT_A)

    return {
        "level": level, "V": adapter.V, "order": order, "doc_len": doc_len,
        "n_train": len(train), "n_test": len(test), "L_over_V": doc_len / adapter.V,
        "uniform": np.log2(adapter.V), "global": g, "sweep": sweep,
        "gain_default": gain_default, "best_a": best_a, "best_gain": best_gain,
        "curve_global": curve_g, "curve_default": curve_def, "curve_best": curve_best,
        "_gm": gm, "_test": test,
    }


def order_sweep(res, orders, a):
    gm, test, base = res["_gm"], res["_test"], res["global"]
    return [(k,) + (lambda c: (c, base - c))(
        evaluate(test, gm, cache_order=k, method="dirichlet", weight=a, g_alpha=G_ALPHA)[0])
        for k in orders]


def print_regime(r):
    print(f"  V={r['V']}  order={r['order']}  doc_len={r['doc_len']}  L/V={r['L_over_V']:.3f}  "
          f"(docs: {r['n_train']} train / {r['n_test']} test)")
    print(f"  uniform baseline                : {r['uniform']:6.3f} bits/symbol")
    print(f"  global only                     : {r['global']:6.3f} bits/symbol")
    print(f"  + cache, a=1 (stage-1 default)  : {r['global']-r['gain_default']:6.3f}  "
          f"(gain {r['gain_default']:+.3f}  <- the cache HURTS out of the box)")
    print(f"  exp 2 -- trust sweep (gain vs Dirichlet a):")
    print("     a    : " + "  ".join(f"{a:>6d}" for a, _, _ in r["sweep"]))
    print("     gain : " + "  ".join(f"{gn:+6.3f}" for _, _, gn in r["sweep"]))
    print(f"  best (oracle) a={r['best_a']:g}: gain {r['best_gain']:+.3f} bits/symbol "
          f"(marginal even when tuned)")


# ------------------------------ run experiments ---------------------------- #
print(f"Loading corpus: {BOOK}")
text = open(ensure_corpus(BOOK), encoding="utf-8").read()
print(f"  {len(text):,} characters\n")

print("=== Char-level (friendly regime) ===")
char = run_regime(text, "char", CHAR_DOC_LEN, CHAR_ORDER)
print_regime(char)
print("\n  exp 1 -- bits/symbol by position (cache warm-up, at best a):")
print("  position bucket:  " + "  ".join(f"{i+1:>5d}" for i in range(8)))
print("  global only       " + "  ".join(f"{v:5.2f}" for v in char["curve_global"]))
print("  + cache (a=1)     " + "  ".join(f"{v:5.2f}" for v in char["curve_default"]))
print(f"  + cache (a={char['best_a']:g})    " + "  ".join(f"{v:5.2f}" for v in char["curve_best"]))

print("\n  exp 3 -- char cache-order sweep (at best a, global model is order-2):")
char_orders = order_sweep(char, [0, 1, 2, 3], char["best_a"])
print("  cache order | +cache bits | gain vs global")
for k, c, gain in char_orders:
    print(f"      {k}       |   {c:6.3f}    |   {gain:+6.3f}")

print("\n=== Word-level (harsh regime: large V, short docs) ===")
word = run_regime(text, "word", WORD_DOC_LEN, WORD_ORDER)
print_regime(word)

# ------------------------------- regime map -------------------------------- #
print("\n=== Regime map ===")
print("  regime           |     V |  L/V  | global | gain@a=1 | best gain (oracle a)")
for r, lbl in [(char, "char (friendly)"), (word, "word (harsh)  ")]:
    print(f"  {lbl} | {r['V']:5d} | {r['L_over_V']:5.2f} | {r['global']:6.3f} | "
          f"{r['gain_default']:+7.3f}  | {r['best_gain']:+.3f} (a={r['best_a']:g})")
print("\n  Takeaway: on real prose the fixed-order cache is marginal-to-harmful in BOTH")
print("  regimes -- the opposite of stage 1's +1.06 bits. Weak within-window burstiness")
print("  vs. a strong global model. This is the empirical motivation for PPM (item 2.5).")

# --------------------------------- plots ----------------------------------- #
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].set_title("Char warm-up: the cache does NOT\nwarm up on real prose")
ax[0].plot(range(1, 9), char["curve_global"], marker="o", label="global only")
ax[0].plot(range(1, 9), char["curve_default"], marker="o", label="+cache (a=1)")
ax[0].plot(range(1, 9), char["curve_best"], marker="o", label=f"+cache (a={char['best_a']:g})")
ax[0].set_xlabel("position bucket (early -> late)"); ax[0].set_ylabel("bits / symbol")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

ax[1].set_title("Gain is dominated by trust (a),\nnot by the data")
ax[1].plot([a for a, _, _ in char["sweep"]], [g for _, _, g in char["sweep"]], marker="s", label="char")
ax[1].plot([a for a, _, _ in word["sweep"]], [g for _, _, g in word["sweep"]], marker="^", label="word")
ax[1].set_xscale("log"); ax[1].set_xlabel("Dirichlet a (trust in global prior)")
ax[1].set_ylabel("bits/symbol saved by cache")
ax[1].axhline(0, color="k", lw=0.8); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)

ax[2].set_title("Regime map: best (oracle) gain\nis marginal everywhere")
labels = ["char\n(friendly)", "word\n(harsh)"]
gains = [char["best_gain"], word["best_gain"]]
ax[2].bar(labels, gains, color=["C0" if g >= 0 else "C3" for g in gains])
ax[2].axhline(0, color="k", lw=0.8)
ax[2].set_ylabel("best bits/symbol saved"); ax[2].grid(alpha=0.3, axis="y")

plt.tight_layout()
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "stage2_realtext.png")
plt.savefig(out_path, dpi=130)
print(f"\nSaved figure -> {out_path}")
