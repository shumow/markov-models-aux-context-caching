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
