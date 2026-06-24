"""
Stage 1: A global (parametric) Markov model augmented with a fixed-order
Markov *cache* estimated online from the current sequence.

The analogy being built:
    global Markov model      <->  LLM weights (parametric / long-term knowledge)
    fixed-order cache        <->  context window (in-context / short-term adaptation)
    interpolation weight     <->  how much the prediction leans on context vs. priors
    cache "warming up"       <->  in-context learning improving with more context

Everything works on sequences of integer symbols, so real tokenized text is a
drop-in: just map tokens -> ints and pass the lists in.

Key design choice for the demo: a SYNTHETIC source with two layers
    G : a single global transition matrix shared by every document
    D : a fresh per-document transition matrix (the document's "local rules")
At each step we sample from D with prob pi_ctx, else from G. The global model,
trained on many documents, can only ever learn G (each document's D is random and
washes out in the average). So the cache gain at test time is exactly the
in-context information the global model provably cannot have -- and pi_ctx is a
clean dial on how much of it exists.
"""

from collections import defaultdict
import numpy as np

LOG2E = 1.0 / np.log(2.0)

# Public API. Downstream consumers (e.g. the TrustIsTheAttackSurface poisoning
# analysis) depend on this surface; treat additions as deliberate and keep it stable.
__all__ = [
    # synthetic source
    "peaky_transition_matrix", "sample_document", "make_corpus",
    # models / predictors
    "MarkovCounts", "BackoffModel", "CachePredictor", "PpmPredictor",
    # distributions / combination
    "global_dist", "combine_linear", "combine_dirichlet",
    # evaluation / use
    "evaluate", "reliance_curve", "evaluate_predictor",
    "make_predictor", "generate", "suggest", "tune_ppm",
]


# --------------------------------------------------------------------------- #
# Synthetic source
# --------------------------------------------------------------------------- #
def peaky_transition_matrix(V, concentration, rng):
    """V x V row-stochastic matrix; small concentration => peaky (low-entropy) rows."""
    return rng.dirichlet(np.full(V, concentration), size=V)


def sample_document(G, D, pi_ctx, length, rng):
    """Generate one document of integer symbols.

    At each step: with prob pi_ctx use the document-specific transitions D,
    otherwise the global transitions G. pi_ctx=0 => pure global (no local
    structure for a cache to find); higher pi_ctx => more burstiness.
    """
    V = G.shape[0]
    seq = np.empty(length, dtype=np.int64)
    seq[0] = rng.integers(V)                      # arbitrary start symbol
    for t in range(1, length):
        prev = seq[t - 1]
        row = D[prev] if rng.random() < pi_ctx else G[prev]
        seq[t] = rng.choice(V, p=row)
    return seq.tolist()


def make_corpus(G, pi_ctx, n_docs, doc_len, concentration, rng):
    """A training corpus: many docs, each with its OWN random D mixed in.
    Returns list of integer-symbol sequences."""
    V = G.shape[0]
    docs = []
    for _ in range(n_docs):
        D = peaky_transition_matrix(V, concentration, rng)
        docs.append(sample_document(G, D, pi_ctx, doc_len, rng))
    return docs


# --------------------------------------------------------------------------- #
# Markov count model (used for BOTH the global model and the online cache)
# --------------------------------------------------------------------------- #
BOS = -1  # sentinel symbol used to left-pad short histories


class MarkovCounts:
    """Order-`order` Markov count table over a vocabulary of size V.

    Same class serves two roles:
      * global model: .fit(corpus) once, then frozen.
      * cache:        start empty, .observe() each symbol as the sequence streams.
    """

    def __init__(self, order, V):
        self.order = order
        self.V = V
        self.counts = defaultdict(lambda: np.zeros(V, dtype=np.float64))

    def _ctx(self, history):
        """Last `order` symbols of history, left-padded with BOS."""
        if self.order == 0:
            return ()
        pad = [BOS] * max(0, self.order - len(history))
        return tuple(pad + history[-self.order:])

    def observe(self, history, symbol):
        self.counts[self._ctx(history)][symbol] += 1.0

    def fit(self, sequences):
        for seq in sequences:
            for t, sym in enumerate(seq):
                self.observe(seq[:t], sym)
        return self

    def raw_counts(self, history):
        """Count vector for this context (zeros if unseen)."""
        return self.counts.get(self._ctx(history), None)


class BackoffModel:
    """Interpolated Witten-Bell back-off over orders 0..max_order.

    A strong, hyperparameter-free global baseline. Add-alpha-to-uniform sends every
    unseen context to 1/V, which is a weak opponent on large vocabularies and
    unfairly flatters the cache. Here an unseen high-order context instead backs off
    to the *next lower order* (ultimately the real unigram distribution), so the
    global model actually knows something everywhere.

    Witten-Bell sets the interpolation weight from how many *distinct* continuations
    a context has been seen with: P_k(w|c) = lam * MLE_k(w|c) + (1-lam) * P_{k-1},
    with lam = N(c) / (N(c) + T(c)), where N(c) is the total count after c and T(c)
    the number of distinct symbols seen after c. lam -> 0 (full back-off) when the
    context is unseen; -> 1 when it is rich and unambiguous. No tuning, and the
    result is a proper normalized distribution (so bits/symbol stays valid).

    Drop-in for MarkovCounts as the *global* model: `global_dist` dispatches on type,
    so `evaluate` and the combiners are unchanged.
    """

    def __init__(self, max_order, V):
        self.max_order = max_order
        self.V = V
        self.levels = [MarkovCounts(k, V) for k in range(max_order + 1)]

    def fit(self, sequences):
        for m in self.levels:
            m.fit(sequences)
        return self

    def dist(self, history):
        p = np.full(self.V, 1.0 / self.V)        # uniform base (the "order -1" prior)
        for level in self.levels:                # interpolate from low order upward
            arr = level.raw_counts(history)
            if arr is None:
                continue                          # context unseen at this order
            N = arr.sum()
            if N == 0:
                continue
            T = float((arr > 0).sum())            # distinct continuations seen
            lam = N / (N + T)
            p = lam * (arr / N) + (1.0 - lam) * p
        return p


# --------------------------------------------------------------------------- #
# Predictive distributions
# --------------------------------------------------------------------------- #
def global_dist(model, history, alpha=0.1):
    """Smoothed global predictive distribution.

    Dispatches on the global model: a BackoffModel uses interpolated Witten-Bell
    back-off; a plain MarkovCounts uses add-alpha smoothing backing off to uniform.
    Signature is stable so `evaluate` and the combiners don't change."""
    if isinstance(model, BackoffModel):
        return model.dist(history)
    V = model.V
    arr = model.raw_counts(history)
    if arr is None:
        return np.full(V, 1.0 / V)
    return (arr + alpha) / (arr.sum() + alpha * V)


def combine_linear(pg, cache, history, lam):
    """Classic cache model: p = lam*global + (1-lam)*cache_MLE.
    If the cache has never seen this context, it contributes nothing (-> pg)."""
    arr = cache.raw_counts(history)
    if arr is None or arr.sum() == 0:
        return pg
    pc = arr / arr.sum()
    return lam * pg + (1.0 - lam) * pc


def combine_dirichlet(pg, cache, history, a):
    """Adaptive (Bayesian) variant: global model is the prior, cache is evidence.
        p = (cache_counts + a*pg) / (cache_total + a)
    The weight on the global prior, a/(n+a), shrinks automatically as the cache
    context accumulates evidence n. No lambda to tune; the 'context fills up'
    behaviour falls out for free."""
    V = cache.V
    arr = cache.raw_counts(history)
    arr = np.zeros(V) if arr is None else arr
    return (arr + a * pg) / (arr.sum() + a)


# --------------------------------------------------------------------------- #
# Prequential evaluation (the cache only ever sees the past -- like an LLM at
# inference time). Returns mean bits/symbol overall and bucketed by position.
# --------------------------------------------------------------------------- #
def evaluate(test_docs, global_model, *, cache_order, method, weight,
             g_alpha=0.1, n_buckets=8):
    """method in {'global', 'linear', 'dirichlet'}; weight is lam or a."""
    V = global_model.V
    total_bits, total_n = 0.0, 0
    bucket_bits = np.zeros(n_buckets)
    bucket_n = np.zeros(n_buckets)

    for seq in test_docs:
        cache = MarkovCounts(cache_order, V) if method != 'global' else None
        L = len(seq)
        for t, sym in enumerate(seq):
            hist = seq[:t]
            pg = global_dist(global_model, hist, alpha=g_alpha)
            if method == 'global':
                p = pg
            elif method == 'linear':
                p = combine_linear(pg, cache, hist, weight)
            elif method == 'dirichlet':
                p = combine_dirichlet(pg, cache, hist, weight)
            else:
                raise ValueError(method)

            bits = -np.log2(max(p[sym], 1e-12))
            total_bits += bits
            total_n += 1
            b = min(n_buckets - 1, int(t * n_buckets / L))
            bucket_bits[b] += bits
            bucket_n[b] += 1

            if cache is not None:
                cache.observe(hist, sym)  # update AFTER scoring

    per_bucket = bucket_bits / np.maximum(bucket_n, 1)
    return total_bits / total_n, per_bucket


def reliance_curve(test_docs, global_model, *, cache_order, a,
                   g_alpha=0.1, n_buckets=8):
    """Diagnostic: how much the Dirichlet-combined model leans on the cache, by position.

    At each step the effective weight on the cache is n_c / (n_c + a), where n_c is the
    cache's count total for the current context and `a` the prior strength -- a direct
    read-out of "how much is the model trusting its context right now." Bucketed by
    position so you can watch context take over (or fail to) as a document streams in.

    Returns (overall_bits, bits_curve, reliance_curve), all prequential. Uses the same
    score-then-observe discipline as `evaluate`."""
    V = global_model.V
    total_bits, total_n = 0.0, 0
    bb = np.zeros(n_buckets)
    bn = np.zeros(n_buckets)
    rb = np.zeros(n_buckets)
    for seq in test_docs:
        cache = MarkovCounts(cache_order, V)
        L = len(seq)
        for t, sym in enumerate(seq):
            hist = seq[:t]
            pg = global_dist(global_model, hist, alpha=g_alpha)
            p = combine_dirichlet(pg, cache, hist, a)
            arr = cache.raw_counts(hist)
            n_c = 0.0 if arr is None else float(arr.sum())
            w = n_c / (n_c + a)                       # effective cache weight
            bits = -np.log2(max(p[sym], 1e-12))
            b = min(n_buckets - 1, int(t * n_buckets / L))
            bb[b] += bits; bn[b] += 1; rb[b] += w
            total_bits += bits; total_n += 1
            cache.observe(hist, sym)                  # update AFTER scoring
    return total_bits / total_n, bb / np.maximum(bn, 1), rb / np.maximum(bn, 1)


# --------------------------------------------------------------------------- #
# Predictors, generation & suggestion
#
# A thin, caller-configurable seam on top of the existing models. The *approach*
# (global / linear / dirichlet -- and 'ppm' once item 2.6 lands) is chosen by the
# caller; the original Markov code is reused, never replaced. The same Predictor
# object is used to score, to generate, and to suggest, so call sites don't change
# when the approach does.
# --------------------------------------------------------------------------- #
class CachePredictor:
    """Next-symbol predictor: a frozen global model + an online cache, combined by
    a chosen method. Implements the Predictor interface used by `generate` and
    `suggest`:

        .dist(history)            -> length-V predictive distribution (sums to 1)
        .observe(history, symbol) -> stream a symbol in (updates the cache)
        .reset()                  -> empty the cache (start a fresh sequence)

    `method` selects the approach: 'global' (no cache), 'linear' (fixed lambda),
    'dirichlet' (adaptive). PPM (item 2.6) will expose this same interface, so
    nothing downstream needs to change to swap it in."""

    def __init__(self, global_model, *, method="dirichlet", cache_order=1,
                 weight=1.0, g_alpha=0.1):
        self.global_model = global_model
        self.V = global_model.V
        self.method = method
        self.cache_order = cache_order
        self.weight = weight
        self.g_alpha = g_alpha
        self.cache = None if method == "global" else MarkovCounts(cache_order, self.V)

    def dist(self, history):
        pg = global_dist(self.global_model, history, alpha=self.g_alpha)
        if self.method == "global":
            return pg
        if self.method == "linear":
            return combine_linear(pg, self.cache, history, self.weight)
        if self.method == "dirichlet":
            return combine_dirichlet(pg, self.cache, history, self.weight)
        raise ValueError(self.method)

    def observe(self, history, symbol):
        if self.cache is not None:
            self.cache.observe(history, symbol)

    def reset(self):
        if self.cache is not None:
            self.cache = MarkovCounts(self.cache_order, self.V)

    def local_reliance(self, history):
        """Weight this prediction places on the local cache vs. the global model,
        in [0, 1] -- 'how much is the model trusting context right now.'"""
        if self.cache is None:
            return 0.0
        arr = self.cache.raw_counts(history)
        n = 0.0 if arr is None else float(arr.sum())
        if n == 0:
            return 0.0
        return (1.0 - self.weight) if self.method == "linear" else n / (n + self.weight)


class PpmPredictor:
    """Variable-order local predictor built ONLINE from the current sequence:
    interpolated PPM with a Witten-Bell escape, bottoming out in the GLOBAL model.

    This is the payoff of the project (dev-plan item 2.6). It is structurally the
    mirror image of BackoffModel: BackoffModel interpolates orders 0..k of the FIXED
    corpus counts down to a uniform base; PpmPredictor interpolates orders 0..D of
    the STREAMING sequence's counts down to the *global model* as its base. So it IS
    the 'global + local' combination, done variable-order.

    Escape uses **absolute discounting**: at each order, every seen continuation
    keeps count (c - d) and the freed mass d*T/N escapes to the shorter context
    (finally to the global model). The behaviour the dev plan asks for follows:
      * a long suffix seen often and near-deterministically (large N, T=1) keeps
        almost all its mass and dominates -- the model copies the longest match;
      * a long suffix seen only once contributes just (1-d) -- so adding higher
        orders never *hurts* on a noisy source (the failure of a Witten-Bell escape,
        which would hand a single spurious match half the mass);
      * an unseen long suffix (N=0) is skipped -- automatic back-off to shorter ones;
      * everything ultimately escapes to the global model, so nothing is ever zero.
    'Saw A B ... now see A -> predict B' is exactly what a transformer induction head
    computes. Unlike the fixed-order cache it is never *told* the order: it discovers
    the right effective order per context. Same .dist/.observe/.reset interface as
    CachePredictor, so it drops into generate / suggest / evaluate_predictor unchanged.

    `max_order` is a ceiling (a budget), not the order it commits to; `discount` is
    the absolute-discount d in (0, 1). `min_order` is the *lowest* local order the
    cache contributes: with a strong high-order global model, set it at (or near) the
    global's order so PPM only adds the LONG-range matches the global cannot capture,
    instead of re-estimating low orders the global already does well (which, from one
    short document, would only add noise -- the item-2.1 lesson). With min_order=0 it
    is the full interpolation down to the unigram cache."""

    def __init__(self, global_model, *, max_order=5, min_order=0, discount=0.75,
                 g_alpha=0.1):
        self.global_model = global_model
        self.V = global_model.V
        self.max_order = max_order
        self.min_order = min_order
        self.discount = discount
        self.g_alpha = g_alpha
        self.levels = [MarkovCounts(o, self.V) for o in range(min_order, max_order + 1)]

    def dist(self, history):
        p = global_dist(self.global_model, history, alpha=self.g_alpha)   # escape base
        d = self.discount
        for level in self.levels:                      # interpolate low -> high order
            arr = level.raw_counts(history)
            if arr is None:
                continue
            N = arr.sum()
            if N == 0:
                continue
            order_p = np.maximum(arr - d, 0.0) / N     # discounted per-symbol mass
            escape = 1.0 - order_p.sum()               # = d*T/N, freed for back-off
            p = order_p + escape * p
        return p

    def observe(self, history, symbol):
        for level in self.levels:
            level.observe(history, symbol)

    def reset(self):
        self.levels = [MarkovCounts(o, self.V)
                       for o in range(self.min_order, self.max_order + 1)]

    def local_reliance(self, history):
        """Weight on the local (variable-order) model vs. the global escape base, in
        [0, 1]. The mass reaching the global base is the product of the per-level
        escape factors, so local reliance = 1 - that product. On a verbatim copy the
        long match has escape ~0, so reliance -> 1 (the model is copying)."""
        global_weight = 1.0
        for level in self.levels:
            arr = level.raw_counts(history)
            if arr is None:
                continue
            N = arr.sum()
            if N == 0:
                continue
            order_mass = (np.maximum(arr - self.discount, 0.0) / N).sum()
            global_weight *= (1.0 - order_mass)        # this level's escape factor
        return 1.0 - global_weight


def make_predictor(global_model, *, approach="dirichlet", cache_order=1,
                   weight=1.0, g_alpha=0.1, ppm_min_order=0, ppm_discount=0.75):
    """Build a caller-configurable predictor. `approach` in
    {'global','linear','dirichlet','ppm'}. For 'ppm', `cache_order` is the maximum
    order (a ceiling, not a commitment; ~5-8 is typical), `ppm_min_order` is the
    lowest local order it contributes (set near a strong global model's order so PPM
    only adds long-range matches). Returns an object with the .dist/.observe/.reset
    interface."""
    if approach in ("global", "linear", "dirichlet"):
        return CachePredictor(global_model, method=approach, cache_order=cache_order,
                              weight=weight, g_alpha=g_alpha)
    if approach == "ppm":
        return PpmPredictor(global_model, max_order=cache_order, min_order=ppm_min_order,
                            discount=ppm_discount, g_alpha=g_alpha)
    raise ValueError(f"unknown approach {approach!r}")


def generate(predictor, length, rng, prompt=None):
    """Autoregressively sample `length` symbols from a predictor, updating it as it
    goes (prequential -- the same score-then-observe discipline as inference). An
    optional `prompt` (list of ints) primes the predictor first. Returns the full
    symbol list (prompt + generated)."""
    seq = []
    for sym in (prompt or []):
        predictor.observe(seq, sym)          # prime: stream the prompt in
        seq.append(sym)
    for _ in range(length):
        p = predictor.dist(seq)
        nxt = int(rng.choice(len(p), p=p))
        predictor.observe(seq, nxt)
        seq.append(nxt)
    return seq


def suggest(predictor, history, k=3):
    """Predictive-text style: the top-k most likely next symbols and probabilities,
    given `history`, as a list of (symbol, prob) in descending order. Read-only --
    does not modify the predictor."""
    p = predictor.dist(history)
    top = np.argsort(p)[::-1][:k]
    return [(int(i), float(p[i])) for i in top]


def evaluate_predictor(test_docs, predictor, *, n_buckets=8, reliance=False):
    """Prequential bits/symbol for ANY Predictor (.dist/.observe/.reset). Resets the
    predictor at the start of each document, scores each symbol, then observes it.

    The additive, approach-agnostic counterpart to `evaluate` (which stays as-is for
    the fixed-order cache). For a CachePredictor it reproduces `evaluate` exactly; for
    a PpmPredictor it scores PPM with no other code change.

    Returns (overall_bits_per_symbol, per_position_bits). With reliance=True also
    returns a third array: the per-position mean `local_reliance` (works for any
    predictor, including PPM)."""
    total_bits, total_n = 0.0, 0
    bb = np.zeros(n_buckets)
    bn = np.zeros(n_buckets)
    rb = np.zeros(n_buckets) if reliance else None
    for seq in test_docs:
        predictor.reset()
        L = len(seq)
        for t, sym in enumerate(seq):
            hist = seq[:t]
            p = predictor.dist(hist)
            bits = -np.log2(max(p[sym], 1e-12))
            b = min(n_buckets - 1, int(t * n_buckets / L))
            bb[b] += bits; bn[b] += 1
            total_bits += bits; total_n += 1
            if reliance:
                rb[b] += predictor.local_reliance(hist)
            predictor.observe(hist, sym)
    curve = bb / np.maximum(bn, 1)
    if reliance:
        return total_bits / total_n, curve, rb / np.maximum(bn, 1)
    return total_bits / total_n, curve


def tune_ppm(dev_docs, global_model, *, max_order=6,
             min_orders=(0, 1, 2, 3, 4, 5), discounts=(0.6, 0.8)):
    """Held-out selection of the PPM escape, by dev bits/symbol (item 3.2).

    Grid-searches `min_order` and `discount` on a dev split held out of training, so
    PPM picks a regime-appropriate escape *automatically* — `min_order≈0` where long
    matches pay (the copy test), `min_order≈global order` on real prose (neutral, no
    blow-up) — instead of relying on a hand-set knob. Returns
    (best_kwargs, dev_bits, table); pass best_kwargs straight to `make_predictor`."""
    table = []
    best = None
    for mo in min_orders:
        if mo > max_order:
            continue
        for d in discounts:
            bits, _ = evaluate_predictor(
                dev_docs, make_predictor(global_model, approach="ppm",
                                         cache_order=max_order, ppm_min_order=mo, ppm_discount=d))
            table.append((mo, d, bits))
            if best is None or bits < best[2]:
                best = (mo, d, bits)
    mo, d, bits = best
    return (dict(approach="ppm", cache_order=max_order, ppm_min_order=mo, ppm_discount=d),
            bits, table)
