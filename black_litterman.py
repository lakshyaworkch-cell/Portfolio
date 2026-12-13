"""
Black-Litterman portfolio construction for the portfolio app.

Used from app.py:
    from black_litterman import render_black_litterman_tab
    render_black_litterman_tab(active=..., returns=..., current_weights=..., values=..., total=...,
                               rf=..., min_w=..., max_w=..., hist_mu=...)

Why it exists
-------------
Plain mean-variance optimisation plugs historical average returns straight into the optimiser.
Those averages are very noisy, so the "optimal" portfolio ends up concentrated in whatever did best
recently. Black-Litterman starts from a neutral prior instead and only tilts away from it where
you state a view.

Steps
-----
1. Prior (equilibrium) excess returns, by reverse optimisation:   Pi = delta * Sigma * w_mkt
   w_mkt = market-capitalisation weights of the stocks in the portfolio. delta = risk aversion,
   either fixed or calibrated so the market portfolio earns a chosen equity risk premium.
2. Views, written as  P * mu = Q  with uncertainty Omega:
   absolute  "AAPL returns 12% a year"        -> a row of P with a single 1
   relative  "NVDA beats MSFT by 4% a year"   -> a row of P with +1 and -1
   Omega_kk = (1 - c_k) / c_k * (P_k tau Sigma P_k')  where c_k is your confidence. At 50% the view
   gets the same weight as the prior; at 99% it nearly overrides it.
3. Posterior (He-Litterman master formula):
      mu_BL    = [ (tau Sigma)^-1 + P' Omega^-1 P ]^-1 [ (tau Sigma)^-1 Pi + P' Omega^-1 Q ]
      Sigma_BL = Sigma + [ (tau Sigma)^-1 + P' Omega^-1 P ]^-1
4. Optimise (max Sharpe / min variance) with mu_BL, within your min and max weight limits.

All returns here are annual. Views are entered as total returns; they are converted to excess
returns by subtracting the risk-free rate (relative views are unaffected).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252

BG = "#0e1117"
PANEL = "#161b22"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GRID = "#30363d"
DARK_RC = {
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "axes.titlecolor": TEXT, "font.size": 11,
}

VIEW_COLUMNS = ["Type", "Stock", "Versus", "View (% p.a.)", "Confidence (%)"]
WEIGHT_SOURCES = ["Market capitalisation (Yahoo Finance)", "Your current portfolio weights", "Equal weights"]


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def annual_covariance(returns: pd.DataFrame, method: str = "ledoit_wolf") -> pd.DataFrame:
    """Annualised covariance of daily returns; Ledoit-Wolf shrinkage (falls back to sample)."""
    x = returns.to_numpy(dtype=float)
    cov = None
    if method == "ledoit_wolf":
        try:
            from sklearn.covariance import LedoitWolf
            cov = LedoitWolf().fit(x).covariance_
        except Exception:
            cov = None
    if cov is None:
        cov = np.cov(x, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov) * TRADING_DAYS
    cov = (cov + cov.T) / 2.0
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def fetch_market_caps(tickers) -> dict:
    """Market capitalisation per ticker from Yahoo Finance (None where unavailable)."""
    from concurrent.futures import ThreadPoolExecutor
    try:
        import yfinance as yf
    except ImportError:
        return {t: None for t in tickers}

    def one(t):
        try:
            v = yf.Ticker(t).fast_info["market_cap"]
            return t, (float(v) if v is not None and np.isfinite(v) and v > 0 else None)
        except Exception:
            return t, None

    tickers = list(tickers)
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(tickers)))) as ex:
        return dict(ex.map(one, tickers))


def market_weights(source: str, tickers: list[str], caps: dict | None,
                   current: pd.Series) -> tuple[pd.Series, str]:
    """The 'market portfolio' the equilibrium returns are reverse-engineered from."""
    note = ""
    if source == WEIGHT_SOURCES[0]:
        have = {t: caps.get(t) for t in tickers} if caps else {}
        if have and all(v for v in have.values()):
            w = pd.Series(have, dtype=float)
            return w / w.sum(), note
        missing = [t for t in tickers if not have.get(t)]
        note = ("Market caps were unavailable for " + ", ".join(missing or tickers) +
                ", so your current portfolio weights were used as the market portfolio instead.")
        source = WEIGHT_SOURCES[1]
    if source == WEIGHT_SOURCES[1]:
        w = current.reindex(tickers).astype(float)
        return w / w.sum(), note
    return pd.Series(1.0 / len(tickers), index=tickers), note


def implied_returns(cov: pd.DataFrame, w_mkt: pd.Series, delta: float) -> pd.Series:
    """Equilibrium excess returns Pi = delta * Sigma * w_mkt."""
    return pd.Series(delta * cov.values @ w_mkt.values, index=cov.index)


def calibrate_delta(cov: pd.DataFrame, w_mkt: pd.Series, risk_premium: float) -> float:
    """delta such that the market portfolio's expected excess return equals `risk_premium`."""
    var = float(w_mkt.values @ cov.values @ w_mkt.values)
    return float(risk_premium / var) if var > 0 else np.nan


def parse_views(views: pd.DataFrame | None, tickers: list[str], rf: float):
    """Turn the views table into (P, Q, confidence, summary rows, issues).

    Q is in excess-return terms for absolute views (the view minus rf) and a plain difference
    for relative views. Incomplete rows are skipped and reported in `issues`.
    """
    n = len(tickers)
    pos = {t: i for i, t in enumerate(tickers)}
    P_rows, Q, conf, info, issues = [], [], [], [], []
    if views is None or len(views) == 0:
        return np.zeros((0, n)), np.zeros(0), np.zeros(0), [], issues

    for i, row in views.reset_index(drop=True).iterrows():
        label = f"Row {i + 1}"
        kind, a, b = row.get("Type"), row.get("Stock"), row.get("Versus")
        val, c = row.get("View (% p.a.)"), row.get("Confidence (%)")
        if pd.isna(a) and pd.isna(val):
            continue                                     # blank row
        if kind not in ("Absolute", "Relative"):
            issues.append(f"{label}: choose a Type (Absolute or Relative). Skipped.")
            continue
        if pd.isna(a) or a not in pos:
            issues.append(f"{label}: choose a stock from your portfolio. Skipped.")
            continue
        if pd.isna(val):
            issues.append(f"{label}: enter a view in % per year. Skipped.")
            continue
        p = np.zeros(n)
        p[pos[a]] = 1.0
        if kind == "Relative":
            if pd.isna(b) or b not in pos or b == a:
                issues.append(f"{label}: a relative view needs a different stock in 'Versus'. Skipped.")
                continue
            p[pos[b]] = -1.0
            q = float(val) / 100.0
            text = f"{a} beats {b} by {val:.1f}% p.a."
        else:
            q = float(val) / 100.0 - rf
            text = f"{a} returns {val:.1f}% p.a."
        cf = 0.5 if pd.isna(c) else float(np.clip(c / 100.0, 0.01, 0.99))
        P_rows.append(p)
        Q.append(q)
        conf.append(cf)
        info.append({"View": text, "Type": kind, "Your view": float(val) / 100.0, "Confidence": cf})
    P = np.array(P_rows) if P_rows else np.zeros((0, n))
    return P, np.array(Q), np.array(conf), info, issues


# --------------------------------------------------------------------------- #
# Black-Litterman maths
# --------------------------------------------------------------------------- #
def _inv(a: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(a)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(a)


def black_litterman(cov: pd.DataFrame, pi: pd.Series, P: np.ndarray, Q: np.ndarray,
                    conf: np.ndarray, tau: float) -> dict:
    """Posterior excess returns and covariance. With no views the posterior equals the prior."""
    S = cov.values
    tauS = tau * S
    inv_tauS = _inv(tauS)
    k = len(Q)
    if k == 0:
        M = tauS
        mu = pi.values.copy()
        omega = np.zeros((0, 0))
    else:
        view_var = np.einsum("ki,ij,kj->k", P, tauS, P)
        omega = np.diag(np.maximum((1.0 - conf) / conf * view_var, 1e-12))
        inv_om = _inv(omega)
        A = inv_tauS + P.T @ inv_om @ P
        M = _inv(A)
        mu = M @ (inv_tauS @ pi.values + P.T @ inv_om @ Q)
    return {
        "mu_excess": pd.Series(mu, index=cov.index),
        "cov_post": pd.DataFrame(S + M, index=cov.index, columns=cov.columns),
        "omega": omega,
    }


def optimise_weights(mu: pd.Series, cov: pd.DataFrame, rf: float, kind: str,
                     min_w: float, max_w: float) -> pd.Series:
    """Long-only weights within [min_w, max_w] summing to 1. kind = 'sharpe' or 'minvar'."""
    n = len(mu)
    if min_w * n > 1 + 1e-9 or max_w * n < 1 - 1e-9:
        raise ValueError("The min / max weight limits are infeasible for this number of stocks.")
    m, S = mu.values, cov.values

    if kind == "sharpe":
        def obj(w):
            v = float(np.sqrt(max(w @ S @ w, 1e-16)))
            return -(float(w @ m) - rf) / v
    else:
        def obj(w):
            return float(w @ S @ w)

    res = minimize(obj, np.repeat(1.0 / n, n), method="SLSQP", bounds=[(min_w, max_w)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 1000, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"Optimisation failed: {res.message}")
    return pd.Series(res.x, index=mu.index)


def perf(w: pd.Series, mu_total: pd.Series, cov: pd.DataFrame, rf: float) -> tuple[float, float, float]:
    """(return, volatility, Sharpe) of weights w given total-return means and covariance."""
    wv = w.reindex(mu_total.index).values
    ret = float(wv @ mu_total.values)
    vol = float(np.sqrt(max(wv @ cov.values @ wv, 0.0)))
    return ret, vol, (ret - rf) / vol if vol > 0 else np.nan


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def _grouped_bars(df: pd.DataFrame, colours: list[str], ylabel: str, title: str):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(9, 4.4))
        k = df.shape[1]
        width = 0.8 / k
        x = np.arange(len(df))
        for j, col in enumerate(df.columns):
            ax.bar(x + (j - (k - 1) / 2) * width, df[col] * 100, width, label=col, color=colours[j % len(colours)])
        ax.set_xticks(x)
        ax.set_xticklabels(df.index)
        ax.axhline(0, color=GRID, lw=0.8)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=13, pad=10)
        ax.grid(axis="y", alpha=0.5)
        leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Streamlit tab
# --------------------------------------------------------------------------- #
def render_black_litterman_tab(active: list, returns: pd.DataFrame, current_weights: pd.Series,
                               values: pd.Series, total: float, rf: float, min_w: float,
                               max_w: float, hist_mu: pd.Series):
    """Black-Litterman controls, views editor, posterior returns and optimised portfolios.

    active          : tickers with shares > 0
    returns         : daily simple returns for `active`
    current_weights : your current portfolio weights (index = active)
    values          : dollar value of each position
    total           : total portfolio value
    rf, min_w, max_w: sidebar settings
    hist_mu         : annualised historical mean returns (for comparison)
    """
    import streamlit as st

    usd = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"
    tickers = list(active)

    @st.cache_data(show_spinner="Fetching market capitalisations...", ttl=86400)
    def get_caps(tk: tuple) -> dict:
        return fetch_market_caps(tk)

    st.caption("Black-Litterman starts from a neutral prior (the returns that would make the market portfolio "
               "optimal) and tilts it only where you state a view. This avoids the extreme, concentrated "
               "portfolios that come from feeding noisy historical average returns into an optimiser. "
               "With no views entered, the result is simply the prior.")

    # ------------------------------------------------------------------ settings
    c1, c2, c3 = st.columns([2.4, 1.6, 1.4])
    source = c1.selectbox("Market portfolio (basis for the prior)", WEIGHT_SOURCES, key="bl_source",
                          help="Equilibrium returns are reverse-engineered from these weights. Using market caps "
                               "restricted to the stocks you hold is an approximation of the true market portfolio.")
    cov_label = c2.selectbox("Covariance", ["Ledoit-Wolf shrinkage", "Sample"], key="bl_cov")
    tau = c3.slider("tau (prior uncertainty)", 0.01, 0.25, 0.05, 0.01, key="bl_tau",
                    help="Scales the uncertainty in the prior. Small tau = trust the prior more. 0.025-0.10 is typical.")

    d1, d2, d3 = st.columns([2.4, 1.6, 1.4])
    prior_mode = d1.selectbox("Prior return level", ["Calibrate to an equity risk premium", "Fixed risk aversion (delta)"],
                              key="bl_prior_mode")
    if prior_mode.startswith("Calibrate"):
        erp = d2.number_input("Market risk premium (% p.a.)", 1.0, 15.0, 5.0, 0.5, key="bl_erp") / 100.0
        delta = None
    else:
        delta = d2.number_input("Risk aversion delta", 0.5, 10.0, 2.5, 0.25, key="bl_delta")
        erp = None
    use_post_cov = d3.checkbox("Use posterior covariance", value=False, key="bl_postcov",
                               help="Adds the estimation uncertainty of the posterior to the covariance used in the "
                                    "optimiser. Slightly more conservative.")

    # ------------------------------------------------------------------ prior
    caps = None
    if source == WEIGHT_SOURCES[0]:
        try:
            caps = get_caps(tuple(tickers))
        except Exception:
            caps = None                      # market_weights() falls back to current weights and says so
    w_mkt, w_note = market_weights(source, tickers, caps, current_weights)
    if w_note:
        st.warning(w_note)

    cov = annual_covariance(returns[tickers], "ledoit_wolf" if cov_label.startswith("Ledoit") else "sample")
    delta_used = delta if delta is not None else calibrate_delta(cov, w_mkt, erp)
    if not np.isfinite(delta_used) or delta_used <= 0:
        st.error("Could not calibrate the prior (zero market variance). Check the stocks and market weights.")
        return
    pi = implied_returns(cov, w_mkt, delta_used)

    # ------------------------------------------------------------------ views
    st.markdown("**Your views** (optional)")
    st.caption("Add a row per view. *Absolute*: the stock's expected total return, e.g. NVDA 15% a year. "
               "*Relative*: the first stock outperforms 'Versus' by this many % a year. "
               "Confidence 50% gives the view the same weight as the prior; 90% makes it dominate.")
    base = pd.DataFrame({"Type": pd.Series(dtype="object"), "Stock": pd.Series(dtype="object"),
                         "Versus": pd.Series(dtype="object"), "View (% p.a.)": pd.Series(dtype="float64"),
                         "Confidence (%)": pd.Series(dtype="float64")})
    views = st.data_editor(
        base, num_rows="dynamic", hide_index=True, width="stretch",
        key="bl_views_" + "-".join(tickers),
        column_config={
            "Type": st.column_config.SelectboxColumn("Type", options=["Absolute", "Relative"], required=True),
            "Stock": st.column_config.SelectboxColumn("Stock", options=tickers, required=True),
            "Versus": st.column_config.SelectboxColumn("Versus (relative only)", options=tickers),
            "View (% p.a.)": st.column_config.NumberColumn("View (% p.a.)", format="%.1f", step=0.5, required=True),
            "Confidence (%)": st.column_config.NumberColumn("Confidence (%)", min_value=1.0, max_value=99.0,
                                                            default=50.0, format="%.0f", step=5.0),
        },
    )
    P, Q, conf, info, issues = parse_views(views, tickers, rf)
    for msg in issues:
        st.warning(msg)

    # ------------------------------------------------------------------ posterior
    bl = black_litterman(cov, pi, P, Q, conf, tau)
    mu_post_total = bl["mu_excess"] + rf
    pi_total = pi + rf
    hist = hist_mu.reindex(tickers).astype(float)
    cov_opt = bl["cov_post"] if use_post_cov else cov

    try:
        w_bl = optimise_weights(mu_post_total, cov_opt, rf, "sharpe", min_w, max_w)
        w_bl_mv = optimise_weights(mu_post_total, cov_opt, rf, "minvar", min_w, max_w)
        w_hist = optimise_weights(hist, cov_opt, rf, "sharpe", min_w, max_w)
    except Exception as e:
        st.error(f"Optimisation failed: {e}")
        return
    w_cur = current_weights.reindex(tickers).astype(float)

    st.session_state["bl_result"] = {
        "weights": w_bl, "min_var_weights": w_bl_mv, "mu_total": mu_post_total, "cov": cov_opt,
        "rf": rf, "n_views": len(Q),
    }

    # ------------------------------------------------------------------ outputs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Risk aversion (delta)", f"{delta_used:.2f}")
    k2.metric("Prior market return", f"{float(w_mkt.values @ pi_total.values):.1%}",
              help="Expected total return of the market portfolio under the prior (risk-free rate + premium).")
    k3.metric("Views used", f"{len(Q)}")
    k4.metric("tau", f"{tau:.2f}")

    st.markdown("**Expected returns: historical vs prior vs posterior**")
    ret_tbl = pd.DataFrame({
        "Market weight": w_mkt,
        "Historical mean": hist,
        "Prior (equilibrium)": pi_total,
        "Posterior (BL)": mu_post_total,
        "Posterior - prior": mu_post_total - pi_total,
    })
    ret_tbl.index.name = "Ticker"
    st.dataframe(ret_tbl.style.format({"Market weight": "{:.1%}", "Historical mean": "{:.1%}",
                                       "Prior (equilibrium)": "{:.1%}", "Posterior (BL)": "{:.1%}",
                                       "Posterior - prior": "{:+.1%}"}), width="stretch")
    if len(Q) == 0:
        st.caption("No views entered, so the posterior equals the prior. The historical means are shown only "
                   "for comparison; Black-Litterman does not use them.")
    else:
        vi = pd.DataFrame(info)
        absolute = P.sum(axis=1) == 1                      # absolute rows have a single +1, relative sum to 0
        vi["Prior says"] = np.where(absolute, P @ pi_total.values, P @ pi.values)
        vi["Posterior says"] = np.where(absolute, P @ mu_post_total.values, P @ bl["mu_excess"].values)
        st.markdown("**How each view moved the numbers**")
        st.dataframe(vi.set_index("View").style.format({"Your view": "{:.1%}", "Confidence": "{:.0%}",
                                                       "Prior says": "{:.1%}", "Posterior says": "{:.1%}"}),
                     width="stretch")
        st.caption("A posterior between the prior and your view reflects your confidence. For relative views the "
                   "numbers are the outperformance spread.")

    st.pyplot(_grouped_bars(pd.DataFrame({"Historical mean": hist, "Prior (equilibrium)": pi_total,
                                          "Posterior (BL)": mu_post_total}),
                            ["#8b949e", "#4cc9f0", "#ffd60a"], "Expected annual return",
                            "Expected returns: historical vs prior vs Black-Litterman"))

    # portfolios
    st.markdown("**Portfolios under the Black-Litterman expected returns**")
    rows = {"Your portfolio": w_cur, "Market portfolio": w_mkt,
            "Max Sharpe (Black-Litterman)": w_bl, "Min Variance (Black-Litterman)": w_bl_mv,
            "Max Sharpe (historical means)": w_hist}
    summary = pd.DataFrame({name: perf(w, mu_post_total, cov_opt, rf) for name, w in rows.items()},
                           index=["Return", "Volatility", "Sharpe"]).T
    st.dataframe(summary.style.format({"Return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}"}),
                 width="content")
    st.caption("Every row is scored with the same Black-Litterman expected returns and covariance, so the "
               "figures are comparable. 'Max Sharpe (historical means)' is what the MPT tab's optimiser would pick "
               "if it used your selected covariance; it scores worse here because it was built on noisy historical "
               "means rather than the posterior.")

    st.markdown("**Weights and rebalance**")
    wt = pd.DataFrame({
        "Your portfolio": w_cur,
        "Market portfolio": w_mkt,
        "Max Sharpe (historical means)": w_hist,
        "Max Sharpe (Black-Litterman)": w_bl,
        "Min Variance (Black-Litterman)": w_bl_mv,
    })
    wt["Rebalance to BL Max Sharpe ($)"] = (w_bl - w_cur) * total
    wt.index.name = "Ticker"
    fmt = {c: "{:.1%}" for c in wt.columns if not c.startswith("Rebalance")}
    fmt["Rebalance to BL Max Sharpe ($)"] = usd
    st.dataframe(wt.style.format(fmt), width="stretch")
    st.caption(f"Optimised weights are limited to between {min_w:.0%} and {max_w:.0%} per stock (sidebar). "
               f"Portfolio value {usd(total)}.")

    st.pyplot(_grouped_bars(pd.DataFrame({"Your portfolio": w_cur, "Max Sharpe (historical means)": w_hist,
                                          "Max Sharpe (Black-Litterman)": w_bl}),
                            ["#ffffff", "#8b949e", "#ffd60a"], "Weight",
                            "Portfolio weights: current vs historical-mean vs Black-Litterman"))

    with st.expander("How to read this and its limits"):
        st.markdown(
            "- **Prior (equilibrium) returns** are not forecasts. They are the returns implied by assuming the "
            "market portfolio is optimal for an average investor, given the covariance.\n"
            "- **Views and confidence**: a view moves the posterior toward your number in proportion to your "
            "confidence relative to the prior's uncertainty (tau). Views on correlated stocks also move each "
            "other's returns.\n"
            "- **Your portfolio's stocks only**: the 'market' here is the set of stocks you hold, weighted by market "
            "cap. That is a pragmatic stand-in for the full market, so the prior will look more extreme than one "
            "built on a broad index.\n"
            "- **Garbage in, garbage out**: the result is only as good as your views. Black-Litterman reduces the "
            "damage from noisy historical averages; it does not create information.\n"
            "- Historical covariance still drives risk. Not financial advice."
        )
