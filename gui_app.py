"""Interactive demo (dev-plan item 2.4).  Run:  streamlit run gui_app.py

A pure VIEW layer over markov_cache.py -- it imports the core library and never
modifies it. Three views let a learner turn the knobs and watch the cause:

  * Warm-up curve   -- bits/symbol vs position (the in-context-learning picture).
  * Streaming view  -- step a single document symbol-by-symbol; see the global,
                       cache and combined distributions, the running bits/symbol,
                       and the reliance gauge n_c/(n_c+a) = "how much the model is
                       trusting its context right now."  Prequential: each symbol
                       is scored BEFORE the cache observes it.
  * Sweeps          -- the stage-1 burstiness and cache-order sweeps, on demand.

Forward-compatible by design: the data source is isolated in build_source() (real
text can be added later) and the combination method is a selectable list that PPM
(item 2.5) can join with no view rework.
"""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from markov_cache import (
    peaky_transition_matrix, make_corpus, sample_document,
    MarkovCounts, BackoffModel, global_dist,
    combine_linear, combine_dirichlet, evaluate, reliance_curve,
)

st.set_page_config(page_title="Markov cache — interactive", layout="wide")


# --------------------------------------------------------------------------- #
# Cached heavy lifting (corpus build + global-model fit). cache_resource is used
# because the fitted model holds a defaultdict-with-lambda and is not picklable.
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Building corpus and fitting the global model...")
def build_source(V, conc_g, conc_d, pi_ctx, n_train, n_test, doc_len, seed, model_kind, order):
    rng = np.random.default_rng(seed)
    G = peaky_transition_matrix(V, conc_g, rng)
    train = make_corpus(G, pi_ctx, n_train, doc_len, conc_d, rng)
    test = make_corpus(G, pi_ctx, n_test, doc_len, conc_d, rng)
    model = BackoffModel(order, V) if model_kind == "Witten-Bell back-off" else MarkovCounts(order, V)
    model.fit(train)
    return G, train, test, model


def method_kwargs(method, lam, a):
    return ("global", None) if method == "global" else \
           ("linear", lam) if method == "linear" else ("dirichlet", a)


# --------------------------------------------------------------------------- #
# Sidebar: the knobs
# --------------------------------------------------------------------------- #
st.sidebar.title("Knobs")
st.sidebar.caption("The synthetic source: a shared global matrix G plus a fresh "
                   "per-document matrix D, mixed with probability pi_ctx.")

V = st.sidebar.slider("V — vocabulary size", 4, 30, 12,
                      help="Small V => order-1 contexts repeat within a document.")
order = st.sidebar.slider("global model order", 1, 3, 1)
cache_order = st.sidebar.slider("cache order", 0, 3, 1,
                                help="Source is order-1; matching it is the sweet spot.")
pi_ctx = st.sidebar.slider("pi_ctx — burstiness", 0.0, 1.0, 0.8, 0.05,
                           help="Fraction of steps drawn from the document-private matrix D.")
doc_len = st.sidebar.slider("doc_len", 100, 800, 500, 50)
conc_g = st.sidebar.slider("conc. G (global)", 0.05, 1.0, 0.5, 0.05)
conc_d = st.sidebar.slider("conc. D (per-doc)", 0.05, 1.0, 0.1, 0.05)
n_train = st.sidebar.select_slider("training documents", [500, 1000, 2000, 3000], 2000)
seed = st.sidebar.number_input("seed", 0, 9999, 0, 1)
model_kind = st.sidebar.selectbox("global model", ["add-alpha", "Witten-Bell back-off"])

st.sidebar.divider()
method = st.sidebar.selectbox("combination method", ["dirichlet", "linear", "global"])
lam = st.sidebar.slider("lambda (linear: weight on GLOBAL)", 0.0, 1.0, 0.4, 0.05,
                        disabled=(method != "linear"))
a = st.sidebar.slider("a (Dirichlet prior strength)", 0.1, 200.0, 1.0,
                      disabled=(method != "dirichlet"))

n_test = 200   # kept modest so the live views stay responsive
G, train, test, gmodel = build_source(V, conc_g, conc_d, pi_ctx, n_train, n_test,
                                      doc_len, seed, model_kind, order)
meth, weight = method_kwargs(method, lam, a)

# --------------------------------------------------------------------------- #
# Header + regime indicator
# --------------------------------------------------------------------------- #
st.title("A Markov model + a Markov cache")
st.caption("global model ↔ LLM weights · cache ↔ context window · "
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
    c3.error("Sparse regime: the fixed-order cache will be mostly noise.")

tab_warm, tab_stream, tab_sweep = st.tabs(
    ["📈 Warm-up curve", "▶️ Streaming view", "🧪 Sweeps"])

# =========================================================================== #
# Tab 1 — warm-up curve
# =========================================================================== #
with tab_warm:
    st.subheader("Does the cache 'warm up' as the document fills?")
    g_bits, g_curve = evaluate(test, gmodel, cache_order=cache_order, method="global", weight=None)
    if meth == "global":
        m_bits, m_curve = g_bits, g_curve
    else:
        m_bits, m_curve = evaluate(test, gmodel, cache_order=cache_order, method=meth, weight=weight)

    k1, k2, k3 = st.columns(3)
    k1.metric("global only", f"{g_bits:.3f} bits/sym")
    k2.metric(f"+cache ({method})", f"{m_bits:.3f} bits/sym",
              delta=f"{m_bits - g_bits:+.3f}", delta_color="inverse")
    _, _, rel = reliance_curve(test, gmodel, cache_order=cache_order,
                               a=(a if method == "dirichlet" else 1.0))
    k3.metric("final reliance on context", f"{rel[-1]:.2f}",
              help="effective cache weight n_c/(n_c+a) in the last position bucket")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    xb = range(1, len(g_curve) + 1)
    ax[0].plot(xb, g_curve, marker="o", label="global only")
    if meth != "global":
        ax[0].plot(xb, m_curve, marker="o", label=f"+cache ({method})")
    ax[0].set_title("bits/symbol vs position"); ax[0].set_xlabel("position bucket")
    ax[0].set_ylabel("bits/symbol"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    ax[1].plot(xb, rel, marker="o", color="C2")
    ax[1].set_title("reliance on context vs position"); ax[1].set_xlabel("position bucket")
    ax[1].set_ylabel("n_c/(n_c+a)"); ax[1].set_ylim(-0.02, 1.0); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Flat global line + descending cache line + climbing reliance = "
               "in-context learning. Push pi_ctx→0 or into the sparse regime to watch it vanish.")

# =========================================================================== #
# Tab 2 — streaming view (the centerpiece)
# =========================================================================== #
with tab_stream:
    st.subheader("Stream one document, symbol by symbol")
    sig = (V, conc_g, conc_d, pi_ctx, doc_len, seed)   # resample when the source changes
    if st.session_state.get("stream_sig") != sig:
        rng = np.random.default_rng(seed + 1)
        D = peaky_transition_matrix(V, conc_d, rng)
        st.session_state.stream_doc = sample_document(G, D, pi_ctx, doc_len, rng)
        st.session_state.stream_sig = sig
        st.session_state.pos = 1
    seq = st.session_state.stream_doc

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("⏮ Reset"):
        st.session_state.pos = 1
    if b2.button("Step +1"):
        st.session_state.pos = min(len(seq) - 1, st.session_state.pos + 1)
    if b3.button("Step +10"):
        st.session_state.pos = min(len(seq) - 1, st.session_state.pos + 10)
    st.session_state.pos = st.slider("position", 1, len(seq) - 1, st.session_state.pos)
    idx = st.session_state.pos

    # Prequential replay up to idx: score each symbol, THEN observe it.
    cache = MarkovCounts(cache_order, V)
    bits_run = np.empty(idx)
    rel_run = np.empty(idx)
    for j in range(idx):
        hist = seq[:j]
        pg = global_dist(gmodel, hist)
        if meth == "global":
            p = pg
        elif meth == "linear":
            p = combine_linear(pg, cache, hist, weight)
        else:
            p = combine_dirichlet(pg, cache, hist, weight)
        bits_run[j] = -np.log2(max(p[seq[j]], 1e-12))
        arr = cache.raw_counts(hist)
        n_c = 0.0 if arr is None else float(arr.sum())
        rel_run[j] = n_c / (n_c + (weight if meth == "dirichlet" else 1.0))
        cache.observe(hist, seq[j])

    # Distributions for the *current* prediction (index idx).
    hist = seq[:idx]
    pg = global_dist(gmodel, hist)
    if meth == "linear":
        pc_disp, p = (cache.raw_counts(hist), combine_linear(pg, cache, hist, weight))
    elif meth == "dirichlet":
        pc_disp, p = (cache.raw_counts(hist), combine_dirichlet(pg, cache, hist, weight))
    else:
        pc_disp, p = (None, pg)
    pc = (pc_disp / pc_disp.sum()) if (pc_disp is not None and pc_disp.sum() > 0) else np.zeros(V)
    true = seq[idx]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("position", f"{idx}/{len(seq)-1}")
    m2.metric("surprise of true symbol", f"{-np.log2(max(p[true],1e-12)):.2f} bits")
    m3.metric("running bits/symbol", f"{bits_run.mean():.3f}")
    m4.metric("reliance n_c/(n_c+a)", f"{rel_run[-1]:.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    xs = np.arange(V)
    ax[0].bar(xs - 0.27, pg, width=0.27, label="global", color="C0")
    if meth != "global":
        ax[0].bar(xs, pc, width=0.27, label="cache (MLE)", color="C1")
    ax[0].bar(xs + 0.27, p, width=0.27, label="combined", color="C2")
    ax[0].axvline(true, color="C3", lw=2, ls="--", label=f"true next = {true}")
    ax[0].set_title(f"next-symbol distributions  (context = {tuple(seq[max(0,idx-order):idx])})")
    ax[0].set_xlabel("symbol"); ax[0].set_ylabel("probability")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, axis="y")

    ax[1].plot(range(1, idx + 1), bits_run, color="C0", label="bits/symbol")
    ax[1].plot(range(1, idx + 1), rel_run * ax[1].get_ylim()[1], color="C2",
               alpha=0.0)  # placeholder to set scale; reliance on twin axis below
    ax2 = ax[1].twinx()
    ax2.plot(range(1, idx + 1), rel_run, color="C2", label="reliance")
    ax2.set_ylim(-0.02, 1.0); ax2.set_ylabel("reliance", color="C2")
    ax[1].set_title("running surprise (blue) and reliance (green)")
    ax[1].set_xlabel("position"); ax[1].set_ylabel("bits/symbol", color="C0")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("The cache is updated only AFTER each symbol is scored — the same "
               "left-to-right discipline an LLM faces at inference time.")

# =========================================================================== #
# Tab 3 — sweeps (slow: behind a button)
# =========================================================================== #
with tab_sweep:
    st.subheader("Stage-1 sweeps (recomputed on demand)")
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
            gb, _ = evaluate(te, gm, cache_order=cache_order, method="global", weight=None)
            cb, _ = evaluate(te, gm, cache_order=cache_order, method="dirichlet", weight=max(a, 1.0))
            gains_pi.append(gb - cb)
            prog.progress((i + 1) / len(pis), f"burstiness sweep... pi={pi}")

        prog.progress(1.0, "cache-order sweep...")
        base, _ = evaluate(test, gmodel, cache_order=cache_order, method="global", weight=None)
        orders = [0, 1, 2, 3]
        gains_k = []
        for k in orders:
            cb, _ = evaluate(test, gmodel, cache_order=k, method="dirichlet", weight=max(a, 1.0))
            gains_k.append(base - cb)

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
        st.info("Press **Run sweeps** to compute the burstiness and cache-order sweeps "
                "for the current knob settings.")
