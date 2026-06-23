"""Empirical verification of the dev-plan section-4 reproducibility checklist.

Runs each checklist item as an assertion and prints PASS/FAIL. Not a demo;
a throwaway audit script so the ticked boxes reflect measured fact.
"""
import re
import pathlib
import numpy as np

from markov_cache import (
    peaky_transition_matrix, make_corpus, sample_document,
    MarkovCounts, BackoffModel, global_dist, combine_linear, combine_dirichlet,
    evaluate, make_predictor, evaluate_predictor, generate, suggest, PpmPredictor,
)
from text_adapter import encode_text

results = []
def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))

HERE = pathlib.Path(__file__).parent
V = 12

def fresh_source(seed):
    rng = np.random.default_rng(seed)
    G = peaky_transition_matrix(V, 0.5, rng)
    train = make_corpus(G, 0.8, 400, 500, 0.1, rng)
    test = make_corpus(G, 0.8, 60, 500, 0.1, rng)
    return G, train, test

print("=== Item 1: every experiment seeded with default_rng(<recorded seed>) ===")
demos = sorted(HERE.glob("demo_*.py")) + [HERE / "gui_app.py"]
seed_re = re.compile(r"default_rng\(\s*([0-9A-Za-z_+\-* ]+?)\s*\)")
# actual code primitives, not the prose words "random"/"rng" in docstrings
rand_re = re.compile(r"np\.random|default_rng|\brng\.|\.shuffle\(|\.permutation\(|\.choice\(|\.integers\(|\.sample\(")
all_ok = True
for f in demos:
    src = f.read_text()
    # strip comments so "random prose" in prose doesn't count as randomness
    code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())
    seeds = seed_re.findall(code)
    uses_rand = bool(rand_re.search(code))
    ok = (len(seeds) > 0) or (not uses_rand)   # seeded, or deterministic (no RNG)
    all_ok &= ok
    status = f"seeds={seeds}" if seeds else ("deterministic (no RNG)" if not uses_rand else "USES RNG, NO SEED")
    print(f"    {f.name}: {status}")
check("1. every driver is seeded or provably deterministic", all_ok)

print("=== Item 2: evaluate() identical on repeat runs with a fixed seed ===")
_, tr1, te1 = fresh_source(0)
gm1 = MarkovCounts(1, V).fit(tr1)
a1, c1 = evaluate(te1, gm1, cache_order=1, method="dirichlet", weight=1.0)
_, tr2, te2 = fresh_source(0)            # rebuild from same seed
gm2 = MarkovCounts(1, V).fit(tr2)
a2, c2 = evaluate(te2, gm2, cache_order=1, method="dirichlet", weight=1.0)
check("2. same seed -> identical bits/symbol & curve",
      a1 == a2 and np.array_equal(c1, c2), f"{a1:.6f} == {a2:.6f}")

print("=== Item 3: predictive dists sum to 1 and are strictly positive ===")
_, train, test = fresh_source(1)
mc = MarkovCounts(1, V).fit(train)
bo = BackoffModel(2, V).fit(train)
cache = MarkovCounts(1, V)
for h in (test[0][:5], test[0][:200]):     # warm the cache a little for the second
    for t, s in enumerate(h):
        cache.observe(h[:t], s)
ppm = make_predictor(bo, approach="ppm", cache_order=5, ppm_min_order=0)
for t, s in enumerate(test[0][:50]):
    ppm.observe(test[0][:t], s)

histories = [[], test[0][:1], test[0][:50], [999_999] * 3, test[1][:200]]
def dist_ok(p):
    p = np.asarray(p)
    return abs(p.sum() - 1.0) < 1e-9 and np.all(p > 0)
ok3 = True
for h in histories:
    pg_a = global_dist(mc, h, alpha=0.1)
    pg_b = global_dist(bo, h)
    lin = combine_linear(pg_a, cache, h, 0.4)
    dir_ = combine_dirichlet(pg_a, cache, h, 1.0)
    pp = ppm.dist(h)
    ok3 &= all(dist_ok(x) for x in (pg_a, pg_b, lin, dir_, pp))
check("3. global(add-a/backoff), linear, dirichlet, ppm all sum→1 and >0", ok3)

print("=== Item 4: combiners reduce to the global model on an EMPTY cache ===")
empty = MarkovCounts(1, V)
pg = global_dist(bo, test[0][:10])
ok4 = (np.array_equal(combine_linear(pg, empty, test[0][:10], 0.4), pg)
       and np.array_equal(combine_dirichlet(pg, empty, test[0][:10], 1.0), pg))
# predictors too: empty CachePredictor and PpmPredictor == global escape base
cp = make_predictor(bo, approach="dirichlet", cache_order=1, weight=1.0)
pp0 = make_predictor(bo, approach="ppm", cache_order=5, ppm_min_order=0)
h = test[0][:10]
ok4 &= np.allclose(cp.dist(h), pg) and np.allclose(pp0.dist(h), global_dist(bo, h))
check("4. linear/dirichlet/cache-predictor/ppm == global on empty cache", ok4)

print("=== Item 5: text adapter round-trips ids→tokens→ids ===")
text = (HERE / "data" / "pride_and_prejudice.txt").read_text(encoding="utf-8")[:50_000]
ok5 = True
for level in ("char", "word"):
    adapter, ids, tokens = encode_text(text, level)
    ok5 &= adapter.roundtrip_ok(tokens) and adapter.decode(ids) == list(tokens)
check("5. char & word adapters are exact inverses", ok5)

print("=== Item 6: GUI streaming running-bits == evaluate_predictor on same doc ===")
# Replicate gui_app.py's streaming loop (lines 182-187) exactly, then compare its
# mean to evaluate_predictor on the same single document with a fresh predictor.
_, _, test6 = fresh_source(2)
seq = test6[0]
pred = make_predictor(bo, approach="dirichlet", cache_order=1, weight=1.0)
pred.reset()
bits_run = np.empty(len(seq))
for j in range(len(seq)):
    hist = seq[:j]
    p = pred.dist(hist)
    bits_run[j] = -np.log2(max(p[seq[j]], 1e-12))
    pred.observe(hist, seq[j])
lib_bits, _ = evaluate_predictor([seq], make_predictor(bo, approach="dirichlet",
                                                       cache_order=1, weight=1.0))
check("6. streaming mean matches library evaluate_predictor", np.isclose(bits_run.mean(), lib_bits),
      f"{bits_run.mean():.6f} == {lib_bits:.6f}")

print("=== Item 7: generate reproducible under fixed seed; suggest valid top-k ===")
mk = lambda: make_predictor(bo, approach="dirichlet", cache_order=1, weight=1.0)
g_a = generate(mk(), 80, np.random.default_rng(7), prompt=seq[:5])
g_b = generate(mk(), 80, np.random.default_rng(7), prompt=seq[:5])
top = suggest(mk(), seq[:10], k=5)
probs = [p for _, p in top]
suggest_ok = (probs == sorted(probs, reverse=True)
              and all(0.0 <= p <= 1.0 for p in probs)
              and all(0 <= i < V for i, _ in top)
              and len({i for i, _ in top}) == len(top))
check("7. generate is seed-reproducible", g_a == g_b)
check("7. suggest returns a descending, valid top-k", suggest_ok, f"probs={[round(p,3) for p in probs]}")

print("=== Item 8: switching approach changes behaviour (core untouched) ===")
s_glob = generate(make_predictor(bo, approach="global"), 120, np.random.default_rng(9), prompt=seq[:5])
s_dir = generate(make_predictor(bo, approach="dirichlet", cache_order=1, weight=1.0),
                 120, np.random.default_rng(9), prompt=seq[:5])
s_ppm = generate(make_predictor(bo, approach="ppm", cache_order=5, ppm_min_order=0),
                 120, np.random.default_rng(9), prompt=seq[:5])
check("8. global vs dirichlet vs ppm streams differ", s_glob != s_dir and s_dir != s_ppm)

print("=== Item 9: PPM dist never returns probability 0 ===")
pp = PpmPredictor(bo, max_order=6, min_order=0)
for t, s in enumerate(seq[:300]):
    pp.observe(seq[:t], s)
ok9 = True
for h in [[], seq[:1], seq[:300], [123456] * 6, list(range(6))]:
    ok9 &= np.all(pp.dist(h) > 0)
check("9. every PPM dist is strictly positive (escapes to global)", ok9)

print("\n" + "=" * 60)
n_pass = sum(ok for _, ok in results)
print(f"SUMMARY: {n_pass}/{len(results)} checks passed")
for name, ok in results:
    if not ok:
        print(f"  FAILED: {name}")
print("=" * 60)
