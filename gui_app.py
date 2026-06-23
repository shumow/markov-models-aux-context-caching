"""Interactive demo (dev-plan items 2.4 + 3.1).  Run:  streamlit run gui_app.py

A pure VIEW layer over markov_cache.py -- it imports the core library and never
modifies it. Everything flows through the caller-configurable predictor seam
(make_predictor / evaluate_predictor), so all four approaches -- global, linear,
dirichlet, and PPM -- share one code path.

Three views:
  * Warm-up curve   -- bits/symbol and reliance vs position.
  * Streaming view  -- step a single document symbol-by-symbol, watching the
                       global vs. combined distribution, the running bits/symbol,
                       and the reliance gauge. Pick the 'repeated passage' source
                       and select approach="ppm" to watch an induction head COPY:
                       its surprise drops to ~0 on the second/third repeat.
  * Sweeps          -- the stage-1 burstiness and cache-order sweeps, on demand.
"""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from markov_cache import (
    peaky_transition_matrix, make_corpus, sample_document,
    MarkovCounts, BackoffModel, global_dist, make_predictor, evaluate_predictor,
)

st.set_page_config(page_title="Markov cache — interactive", layout="wide")


@st.cache_resource(show_spinner="Building corpus and fitting the global model...")
def build_source(V, conc_g, conc_d, pi_ctx, n_train, n_test, doc_len, seed, model_kind, order):
    rng = np.random.default_rng(seed)
    G = peaky_transition_matrix(V, conc_g, rng)
    train = make_corpus(G, pi_ctx, n_train, doc_len, conc_d, rng)
    test = make_corpus(G, pi_ctx, n_test, doc_len, conc_d, rng)
    model = BackoffModel(order, V) if model_kind == "Witten-Bell back-off" else MarkovCounts(order, V)
    model.fit(train)
    return G, train, test, model


# --------------------------------------------------------------------------- #
# Sidebar: the knobs
# --------------------------------------------------------------------------- #
st.sidebar.title("Knobs")
st.sidebar.caption("Synthetic source: a shared global matrix G plus a fresh "
                   "per-document matrix D, mixed with probability pi_ctx.")

V = st.sidebar.slider("V — vocabulary size", 4, 30, 12)
order = st.sidebar.slider("global model order", 1, 3, 1)
cache_order = st.sidebar.slider("cache order (linear/dirichlet)", 0, 3, 1)
pi_ctx = st.sidebar.slider("pi_ctx — burstiness", 0.0, 1.0, 0.8, 0.05)
doc_len = st.sidebar.slider("doc_len", 100, 800, 500, 50)
conc_g = st.sidebar.slider("conc. G (global)", 0.05, 1.0, 0.5, 0.05)
conc_d = st.sidebar.slider("conc. D (per-doc)", 0.05, 1.0, 0.1, 0.05)
n_train = st.sidebar.select_slider("training documents", [500, 1000, 2000, 3000], 2000)
seed = st.sidebar.number_input("seed", 0, 9999, 0, 1)
model_kind = st.sidebar.selectbox("global model", ["add-alpha", "Witten-Bell back-off"])

st.sidebar.divider()
method = st.sidebar.selectbox("approach", ["dirichlet", "linear", "global", "ppm"],
                              help="ppm = variable-order induction predictor (item 2.6)")
lam = st.sidebar.slider("lambda (linear: weight on GLOBAL)", 0.0, 1.0, 0.4, 0.05,
                        disabled=(method != "linear"))
a = st.sidebar.slider("a (Dirichlet prior strength)", 0.1, 200.0, 1.0,
                      disabled=(method != "dirichlet"))
ppm_max = st.sidebar.slider("PPM max order", 1, 10, 6, disabled=(method != "ppm"))
ppm_min = st.sidebar.slider("PPM min order", 0, 5, 0, disabled=(method != "ppm"),
                            help="set near the global's order to add only long-range matches")
ppm_disc = st.sidebar.slider("PPM discount d", 0.1, 0.95, 0.75, 0.05, disabled=(method != "ppm"))

n_test = 150
G, train, test, gmodel = build_source(V, conc_g, conc_d, pi_ctx, n_train, n_test,
                                      doc_len, seed, model_kind, order)


def build_predictor(approach=None):
    """The single place the caller's approach is turned into a Predictor."""
    approach = approach or method
    if approach == "ppm":
        return make_predictor(gmodel, approach="ppm", cache_order=ppm_max,
                              ppm_min_order=ppm_min, ppm_discount=ppm_disc)
    if approach == "linear":
        return make_predictor(gmodel, approach="linear", cache_order=cache_order, weight=lam)
    if approach == "dirichlet":
        return make_predictor(gmodel, approach="dirichlet", cache_order=cache_order, weight=a)
    return make_predictor(gmodel, approach="global")


# --------------------------------------------------------------------------- #
# Header + regime indicator
# --------------------------------------------------------------------------- #
st.title("A Markov model + a Markov cache")
st.caption("global model ↔ LLM weights · cache/PPM ↔ context window · "
           "combination weight ↔ how much a prediction leans on context")

L_over_V = doc_len / V
c1, c2, c3 = st.columns(3)
c1.metric("uniform baseline", f"{np.log2(V):.2f} bits", help="log2(V)")
c2.metric("L / V  (visits per order-1 context)", f"{L_over_V:.1f}")
if L_over_V > 10:
    c3.success("Healthy regime: contexts repeat enough to estimate.")
elif L_over_V >= 3:
    c3.warning("Borderline: order-1 contexts are getting sparse.")
else:
    c3.error("Sparse regime: a fixed-order cache will be mostly noise.")

tab_warm, tab_stream, tab_sweep = st.tabs(
    ["📈 Warm-up curve", "▶️ Streaming view", "🧪 Sweeps"])

# =========================================================================== #
# Tab 1 — warm-up curve (predictor seam; works for PPM too)
# =========================================================================== #
with tab_warm:
    st.subheader("Does the local model 'warm up' as the document fills?")
    g_bits, g_curve = evaluate_predictor(test, build_predictor("global"))
    if method == "global":
        m_bits, m_curve = g_bits, g_curve
        rel = np.zeros_like(g_curve)
    else:
        m_bits, m_curve, rel = evaluate_predictor(test, build_predictor(), reliance=True)

    k1, k2, k3 = st.columns(3)
    k1.metric("global only", f"{g_bits:.3f} bits/sym")
    k2.metric(f"+{method}", f"{m_bits:.3f} bits/sym",
              delta=f"{m_bits - g_bits:+.3f}", delta_color="inverse")
    k3.metric("final reliance on context", f"{rel[-1]:.2f}",
              help="weight on the local model (cache or PPM) in the last position bucket")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    xb = range(1, len(g_curve) + 1)
    ax[0].plot(xb, g_curve, marker="o", label="global only")
    if method != "global":
        ax[0].plot(xb, m_curve, marker="o", label=f"+{method}")
    ax[0].set_title("bits/symbol vs position"); ax[0].set_xlabel("position bucket")
    ax[0].set_ylabel("bits/symbol"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    ax[1].plot(xb, rel, marker="o", color="C2")
    ax[1].set_title("reliance on context vs position"); ax[1].set_xlabel("position bucket")
    ax[1].set_ylabel("local weight"); ax[1].set_ylim(-0.02, 1.0); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Flat global line + descending local line + climbing reliance = in-context learning. "
               "Push pi_ctx→0 or into the sparse regime to watch it vanish.")

# =========================================================================== #
# Tab 2 — streaming view (synthetic OR a repeated passage that PPM can copy)
# =========================================================================== #
with tab_stream:
    st.subheader("Stream one document, symbol by symbol")
    src = st.radio("document source", ["synthetic", "repeated passage (copy test)"], horizontal=True,
                   help="On the repeated passage, select approach=ppm and watch the surprise hit ~0 on later copies.")

    sig = (V, conc_g, conc_d, pi_ctx, doc_len, seed, src)   # NB: not method -> compare approaches on one doc
    if st.session_state.get("stream_sig") != sig:
        rng = np.random.default_rng(seed + 1)
        if src == "synthetic":
            D = peaky_transition_matrix(V, conc_d, rng)
            st.session_state.stream_doc = sample_document(G, D, pi_ctx, doc_len, rng)
        else:
            plen = max(10, doc_len // 8)
            reps = max(3, doc_len // plen)
            passage = rng.integers(0, V, size=plen).tolist()
            st.session_state.stream_doc = (passage * reps)
        st.session_state.stream_sig = sig
        st.session_state.pos = 1
    seq = st.session_state.stream_doc

    b1, b2, b3, _ = st.columns(4)
    if b1.button("⏮ Reset"):
        st.session_state.pos = 1
    if b2.button("Step +1"):
        st.session_state.pos = min(len(seq) - 1, st.session_state.pos + 1)
    if b3.button("Step +10"):
        st.session_state.pos = min(len(seq) - 1, st.session_state.pos + 10)
    st.session_state.pos = st.slider("position", 1, len(seq) - 1, st.session_state.pos)
    idx = st.session_state.pos

    # Prequential replay up to idx through the predictor seam (score, THEN observe).
    pred = build_predictor()
    pred.reset()
    bits_run = np.empty(idx)
    rel_run = np.empty(idx)
    for j in range(idx):
        hist = seq[:j]
        p = pred.dist(hist)
        bits_run[j] = -np.log2(max(p[seq[j]], 1e-12))
        rel_run[j] = pred.local_reliance(hist)
        pred.observe(hist, seq[j])

    hist = seq[:idx]
    pg = global_dist(gmodel, hist)
    p = pred.dist(hist)
    true = seq[idx]
    # Optional cache-MLE bar (only the fixed-order cache exposes a single context).
    cache_mle = None
    if method in ("linear", "dirichlet"):
        arr = pred.cache.raw_counts(hist)
        if arr is not None and arr.sum() > 0:
            cache_mle = arr / arr.sum()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("position", f"{idx}/{len(seq)-1}")
    m2.metric("surprise of true symbol", f"{-np.log2(max(p[true],1e-12)):.2f} bits")
    m3.metric("running bits/symbol", f"{bits_run.mean():.3f}")
    m4.metric("reliance on context", f"{rel_run[-1]:.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    xs = np.arange(V)
    ax[0].bar(xs - 0.27, pg, width=0.27, label="global (base)", color="C0")
    if cache_mle is not None:
        ax[0].bar(xs, cache_mle, width=0.27, label="cache (MLE)", color="C1")
    ax[0].bar(xs + 0.27, p, width=0.27, label="combined", color="C2")
    ax[0].axvline(true, color="C3", lw=2, ls="--", label=f"true next = {true}")
    ax[0].set_title(f"next-symbol distributions  (approach = {method})")
    ax[0].set_xlabel("symbol"); ax[0].set_ylabel("probability")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, axis="y")

    ax[1].plot(range(1, idx + 1), bits_run, color="C0")
    ax2 = ax[1].twinx()
    ax2.plot(range(1, idx + 1), rel_run, color="C2")
    ax2.set_ylim(-0.02, 1.0); ax2.set_ylabel("reliance", color="C2")
    ax[1].set_title("running surprise (blue) and reliance (green)")
    ax[1].set_xlabel("position"); ax[1].set_ylabel("bits/symbol", color="C0")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    if src.startswith("repeated"):
        st.caption("Repeated passage: with approach=ppm the surprise collapses toward 0 on the 2nd/3rd "
                   "copy (it copies the long match) while a fixed order-1 cache stays high. Induction, live.")
    else:
        st.caption("The local model is updated only AFTER each symbol is scored — the left-to-right "
                   "discipline an LLM faces at inference time.")

# =========================================================================== #
# Tab 3 — sweeps (slow: behind a button)
# =========================================================================== #
with tab_sweep:
    st.subheader("Stage-1 sweeps (fixed-order cache, recomputed on demand)")
    st.caption("These rebuild corpora and run many evaluations, so they are not live.")
    if st.button("Run sweeps", type="primary"):
        prog = st.progress(0.0, "burstiness sweep...")
        pis = [0.0, 0.2, 0.4, 0.6, 0.8]
        gains_pi = []
        for i, pi in enumerate(pis):
            r = np.random.default_rng(100)
            Gp = peaky_transition_matrix(V, conc_g, r)
            tr = make_corpus(Gp, pi, 1500, doc_len, conc_d, r)
            te = make_corpus(Gp, pi, 250, doc_len, conc_d, r)
            gm = MarkovCounts(order, V).fit(tr)
            gb, _ = evaluate_predictor(te, make_predictor(gm, approach="global"))
            cb, _ = evaluate_predictor(te, make_predictor(gm, approach="dirichlet",
                                                          cache_order=cache_order, weight=max(a, 1.0)))
            gains_pi.append(gb - cb)
            prog.progress((i + 1) / len(pis), f"burstiness sweep... pi={pi}")

        prog.progress(1.0, "cache-order sweep...")
        base, _ = evaluate_predictor(test, make_predictor(gmodel, approach="global"))
        orders = [0, 1, 2, 3]
        gains_k = [base - evaluate_predictor(
            test, make_predictor(gmodel, approach="dirichlet", cache_order=k, weight=max(a, 1.0)))[0]
            for k in orders]

        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        ax[0].plot(pis, gains_pi, marker="s", color="C3")
        ax[0].axhline(0, color="k", lw=0.8); ax[0].set_title("gain vs burstiness (pi_ctx)")
        ax[0].set_xlabel("pi_ctx"); ax[0].set_ylabel("bits saved"); ax[0].grid(alpha=0.3)
        ax[1].bar([str(k) for k in orders], gains_k, color="C2")
        ax[1].axhline(0, color="k", lw=0.8); ax[1].set_title("gain vs cache order")
        ax[1].set_xlabel("cache order"); ax[1].set_ylabel("bits saved"); ax[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()
        st.pyplot(fig)
    else:
        st.info("Press **Run sweeps** to compute the burstiness and cache-order sweeps.")
