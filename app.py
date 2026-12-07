"""
CVaR (Expected Shortfall) analysis and backtesting for the portfolio app.

Used from app.py:
    from cvar_backtest import render_cvar_tab
    render_cvar_tab(active=active, returns=returns[active], values=val_now, total=total)

CVaR(c) is the average loss on the days when the loss is at least as large as VaR(c).

Two estimators:
  * parametric (normal, zero mean):  VaR = z * sd,  CVaR = phi(z) / (1 - c) * sd
    Both scale with sqrt(horizon).
  * historical simulation: the empirical quantile / tail mean of portfolio P&L, using
    overlapping h-day sums for horizons longer than one day.

CVaR is homogeneous of degree one in the position vector, so the Euler decomposition holds:
    Component CVaR_i = x_i * dCVaR/dx_i   and   sum_i Component CVaR_i = Portfolio CVaR.
  parametric : Component_i = x_i * k * (S x)_i / sqrt(x'Sx),  k = phi(z)/(1-c) * sqrt(h)
  historical : Component_i = -x_i * mean(r_i on the portfolio's tail days)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Same dark palette as app.py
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

METHODS = {"Parametric (normal)": "parametric", "Historical simulation": "historical"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _multipliers(confidence: float, horizon: int) -> tuple[float, float]:
    """(z, k) such that VaR = z * sd and CVaR = k * sd for a zero-mean normal, horizon included."""
    from scipy.stats import norm

    z = float(norm.ppf(confidence))
    k = float(norm.pdf(z) / (1.0 - confidence))
    s = float(np.sqrt(horizon))
    return z * s, k * s


def _hist_tail(pnl: np.ndarray, confidence: float):
    """Historical (VaR, CVaR, tail mask) of a P&L vector. Both are returned as positive losses."""
    q = np.quantile(pnl, 1.0 - confidence)
    tail = pnl <= q
    return float(-q), float(-pnl[tail].mean()), tail


# --------------------------------------------------------------------------- #
# CVaR analysis
# --------------------------------------------------------------------------- #
def risk_analysis(returns: pd.DataFrame, values: pd.Series, confidence: float = 0.95,
                  horizon: int = 1, method: str = "parametric") -> dict:
    """Portfolio CVaR (plus VaR for reference) and its decomposition by position.

    values = dollar value of each position (x). Returns the table described in the module docstring:
      Marginal CVaR    : $ of CVaR per extra $1 in the stock (shown per $1,000)
      Component CVaR   : x_i * marginal; adds up exactly to Portfolio CVaR
      Incremental CVaR : CVaR(all) - CVaR(all except i)
      Standalone CVaR  : CVaR of the position held alone
    """
    tickers = list(values.index)
    x = values.values.astype(float)
    n = len(x)

    if method == "parametric":
        cov = returns[tickers].cov().values          # daily
        z, k = _multipliers(confidence, horizon)

        def sd_of(vec, idx=None):
            c = cov if idx is None else cov[np.ix_(idx, idx)]
            return float(np.sqrt(max(vec @ c @ vec, 0.0)))

        sd = sd_of(x)
        port_var, port_cvar = z * sd, k * sd
        marginal = k * (cov @ x) / sd if sd > 0 else np.zeros(n)
        component = x * marginal
        standalone = k * np.sqrt(np.diag(cov)) * x
        incremental = np.array([
            port_cvar - (k * sd_of(x[np.arange(n) != i], np.arange(n)[np.arange(n) != i]) if n > 1 else 0.0)
            for i in range(n)
        ])
        n_obs = len(returns)
    elif method == "historical":
        R = returns[tickers]
        if horizon > 1:
            R = R.rolling(horizon).sum().dropna()    # overlapping h-day returns
        R = R.values
        if len(R) < 50:
            raise ValueError("Not enough history for a historical-simulation estimate.")
        pnl = R @ x
        port_var, port_cvar, tail = _hist_tail(pnl, confidence)
        component = -x * R[tail].mean(axis=0)        # sums exactly to port_cvar
        marginal = component / x
        standalone = np.array([_hist_tail(x[i] * R[:, i], confidence)[1] for i in range(n)])
        incremental = np.array([
            port_cvar - (_hist_tail(pnl - x[i] * R[:, i], confidence)[1] if n > 1 else 0.0)
            for i in range(n)
        ])
        n_obs = len(R)
    else:
        raise ValueError(f"Unknown method: {method}")

    table = pd.DataFrame({
        "Value ($)": x,
        "Weight": x / x.sum(),
        "Marginal CVaR (per $1,000)": marginal * 1000,
        "Component CVaR ($)": component,
        "% of CVaR": component / port_cvar if port_cvar > 0 else 0.0,
        "Incremental CVaR ($)": incremental,
        "Standalone CVaR ($)": standalone,
    }, index=tickers)
    return {
        "table": table,
        "portfolio_cvar": float(port_cvar),
        "portfolio_var": float(port_var),
        "standalone_sum": float(standalone.sum()),
        "diversification_benefit": float(standalone.sum() - port_cvar),
        "n_obs": int(n_obs),
        "method": method,
    }


# --------------------------------------------------------------------------- #
# Backtesting
# --------------------------------------------------------------------------- #
def backtest_risk(port_ret: pd.Series, confidence: float = 0.95, window: int = 250,
                  method: str = "parametric") -> pd.DataFrame:
    """Rolling one-day-ahead VaR / CVaR forecasts versus realised portfolio returns.

    The forecast for day t uses only the `window` returns ending at t-1 (no look-ahead).
    Returns a frame indexed by date with realised return, VaR, CVaR (as positive return-losses),
    the window's root-mean-square volatility, and a breach flag (loss > VaR).
    """
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.stats import norm

    r = port_ret.values.astype(float)
    if len(r) < window + 60:
        raise ValueError(f"Need at least {window + 60} daily returns for a {window}-day window "
                         f"(have {len(r)}). Shorten the window or lengthen the history.")
    W = sliding_window_view(r, window)[:-1]          # row i = returns i .. i+window-1, forecasts day i+window
    realised = r[window:]
    sigma = np.sqrt((W ** 2).mean(axis=1))           # zero-mean volatility, matches the parametric model

    if method == "parametric":
        z = norm.ppf(confidence)
        k = norm.pdf(z) / (1.0 - confidence)
        var, cvar = z * sigma, k * sigma
    elif method == "historical":
        q = np.quantile(W, 1.0 - confidence, axis=1)
        mask = W <= q[:, None]
        var = -q
        cvar = -(W * mask).sum(axis=1) / mask.sum(axis=1)
    else:
        raise ValueError(f"Unknown method: {method}")

    out = pd.DataFrame({"return": realised, "var": var, "cvar": cvar, "sigma": sigma},
                       index=port_ret.index[window:])
    out["breach"] = (-out["return"]) > out["var"]
    return out


def backtest_stats(bt: pd.DataFrame, confidence: float) -> dict:
    """Coverage tests for VaR and an exceedance-residual test for CVaR.

    Kupiec POF          : is the breach frequency equal to 1 - confidence?   (chi2, 1 df)
    Christoffersen ind. : are breaches independent (no clustering)?          (chi2, 1 df)
    Conditional coverage: Kupiec + independence jointly                      (chi2, 2 df)
    CVaR residual test  : McNeil-Frey. On breach days, (loss - CVaR) / sigma should average
                          zero; a significantly positive mean means CVaR is understated.
                          (one-sided t-test, needs >= 5 breaches)
    """
    from scipy.special import xlogy
    from scipy.stats import chi2, ttest_1samp

    p = 1.0 - confidence
    hit = bt["breach"].values.astype(int)
    n, x = len(hit), int(hit.sum())

    def loglik(prob, k, m):
        return xlogy(m - k, 1.0 - prob) + xlogy(k, prob)

    lr_pof = max(-2.0 * (loglik(p, x, n) - loglik(x / n, x, n)), 0.0)

    a, b = hit[:-1], hit[1:]
    n00 = int(((a == 0) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n11 = int(((a == 1) & (b == 1)).sum())
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr_ind = max(-2.0 * (ll0 - ll1), 0.0)
    lr_cc = lr_pof + lr_ind

    exc = bt[bt["breach"]]
    es_p = es_t = ratio = np.nan
    if len(exc) >= 5:
        resid = ((-exc["return"]) - exc["cvar"]) / exc["sigma"]
        es_t, es_p = ttest_1samp(resid, 0.0, alternative="greater")
        ratio = float((-exc["return"]).mean() / exc["cvar"].mean())

    zone = None
    if abs(confidence - 0.99) < 1e-9 and n >= 250:      # Basel traffic light: 250 days at 99%
        last = int(hit[-250:].sum())
        zone = ("Green" if last <= 4 else "Yellow" if last <= 9 else "Red", last)

    return {
        "n": n, "breaches": x, "expected": n * p, "rate": x / n,
        "kupiec_lr": lr_pof, "kupiec_p": float(chi2.sf(lr_pof, 1)),
        "ind_lr": lr_ind, "ind_p": float(chi2.sf(lr_ind, 1)),
        "cc_lr": lr_cc, "cc_p": float(chi2.sf(lr_cc, 2)),
        "es_t": float(es_t) if np.isfinite(es_t) else np.nan,
        "es_p": float(es_p) if np.isfinite(es_p) else np.nan,
        "es_ratio": ratio, "zone": zone,
    }


def plot_backtest(bt: pd.DataFrame, confidence: float, title: str = ""):
    """Realised daily return against the -VaR and -CVaR forecasts, breaches marked (dark mode)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.plot(bt.index, bt["return"], color=MUTED, lw=0.7, label="Realised daily return")
        ax.plot(bt.index, -bt["var"], color="#ffd60a", lw=1.4, label=f"-VaR {confidence:.0%}")
        ax.plot(bt.index, -bt["cvar"], color="#4cc9f0", lw=1.4, label=f"-CVaR {confidence:.0%}")
        br = bt[bt["breach"]]
        ax.scatter(br.index, br["return"], color="#ff6b6b", s=26, zorder=5,
                   edgecolors=BG, linewidths=0.8, label=f"VaR breaches ({len(br)})")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
        ax.set_ylabel("Portfolio return (1 day)")
        ax.set_title(title or "Backtest: realised returns vs VaR / CVaR forecasts", fontsize=13, pad=10)
        ax.grid(alpha=0.5)
        leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="lower left", ncol=2)
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()
    return fig


def plot_risk_contribution(table: pd.DataFrame):
    """Share of portfolio value vs share of portfolio CVaR for each stock (dark mode)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        x, wd = np.arange(len(table)), 0.4
        ax.bar(x - wd / 2, table["Weight"] * 100, wd, color="#4cc9f0", label="Share of portfolio value")
        ax.bar(x + wd / 2, table["% of CVaR"] * 100, wd, color="#ff6b6b", label="Share of portfolio CVaR")
        ax.set_xticks(x)
        ax.set_xticklabels(table.index)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_ylabel("Share of total (%)")
        ax.set_title("Where the tail risk comes from: value vs CVaR contribution", fontsize=13, pad=10)
        ax.grid(axis="y", alpha=0.5)
        leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Streamlit tab
# --------------------------------------------------------------------------- #
def render_cvar_tab(active: list, returns: pd.DataFrame, values: pd.Series, total: float):
    """CVaR table and charts, followed by the backtest.

    active  : tickers with shares > 0
    returns : daily simple returns for `active`
    values  : dollar value of each active position (shares x price snapshot)
    total   : total portfolio value
    """
    import streamlit as st

    usd = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"

    st.caption("CVaR (Expected Shortfall) is the average loss on the days when the loss is at least as large "
               "as the VaR threshold. It answers 'how bad is it when it is bad?' and, unlike VaR, it "
               "reflects the shape of the tail and is sub-additive. Positions use your shares and the "
               "price snapshot.")

    c1, c2, c3, _ = st.columns([1.2, 1.2, 1.8, 3])
    conf = c1.selectbox("Confidence level", [0.90, 0.95, 0.975, 0.99], index=1,
                        format_func=lambda c: f"{c:.1%}".replace(".0%", "%"), key="cvar_conf")
    horizon = int(c2.number_input("Horizon (days)", min_value=1, max_value=30, value=1, step=1, key="cvar_h"))
    method_label = c3.selectbox("Method", list(METHODS), key="cvar_method")
    method = METHODS[method_label]

    try:
        rk = risk_analysis(returns, values, conf, horizon, method)
    except Exception as e:
        st.error(f"Could not compute CVaR: {e}")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Portfolio CVaR ({conf:.1%}, {horizon}d)".replace(".0%", "%"), usd(rk["portfolio_cvar"]))
    k2.metric("CVaR as % of value", f"{rk['portfolio_cvar'] / total:.2%}")
    k3.metric("VaR (reference)", usd(rk["portfolio_var"]))
    k4.metric("Diversification benefit", usd(rk["diversification_benefit"]))

    tbl = rk["table"].copy()
    tbl.index.name = "Ticker"
    st.dataframe(
        tbl.style.format({"Value ($)": usd, "Weight": "{:.1%}", "Marginal CVaR (per $1,000)": "${:,.2f}",
                          "Component CVaR ($)": usd, "% of CVaR": "{:.1%}", "Incremental CVaR ($)": usd,
                          "Standalone CVaR ($)": usd}),
        width="stretch",
    )
    note = (f"Component CVaR adds up to the portfolio CVaR ({usd(tbl['Component CVaR ($)'].sum())}). "
            "Stocks whose % of CVaR is bigger than their weight add more tail risk than their size suggests. ")
    if method == "historical":
        note += (f"Based on {rk['n_obs']:,} {'overlapping ' if horizon > 1 else ''}{horizon}-day observations; "
                 "the tail contains only a few of them, so estimates are noisy at high confidence levels.")
    else:
        note += "Assumes normally distributed returns with zero mean, which understates fat tails."
    st.caption(note)

    cl, cr = st.columns([3, 2])
    with cl:
        st.pyplot(plot_risk_contribution(rk["table"]))
    with cr:
        with st.expander("What do these measures mean?", expanded=True):
            st.markdown(
                "- **CVaR / Expected Shortfall**: the expected loss given that the loss exceeds VaR.\n"
                "- **Marginal CVaR**: how much portfolio CVaR rises if you add another $1,000 to that stock.\n"
                "- **Component CVaR**: that stock's share of today's CVaR (marginal x position size). "
                "The components add up exactly to the portfolio CVaR.\n"
                "- **Incremental CVaR**: the exact change in CVaR from holding the whole position versus none of it.\n"
                "- **Standalone CVaR**: the stock's CVaR on its own. Their sum minus portfolio CVaR is the "
                "diversification benefit.\n\n"
                "For a normal distribution CVaR is about 1.25x VaR at 95% and 1.15x at 99%. A historical "
                "ratio well above that points to fat tails."
            )

    # ------------------------------------------------------------------ Backtest
    st.divider()
    st.subheader("Backtest")
    st.caption("Rolling one-day-ahead forecasts: each day's VaR and CVaR use only the preceding estimation "
               "window, then are compared with that day's realised portfolio return. The test portfolio "
               "holds today's weights constant over the whole history (a hypothetical backtest), using the "
               "confidence level and method chosen above.")

    max_win = max(60, len(returns) - 120)
    default_win = int(min(250, max_win))
    window = int(st.slider("Estimation window (trading days)", 60, max(max_win, 61), max(default_win, 60),
                           10, key="bt_window"))

    w = (values / values.sum()).reindex(active)
    port_ret = (returns[active] @ w.values).dropna()
    try:
        bt = backtest_risk(port_ret, conf, window, method)
        stt = backtest_stats(bt, conf)
    except Exception as e:
        st.warning(str(e))
        return

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Test days", f"{stt['n']:,}")
    b2.metric("VaR breaches", f"{stt['breaches']}", f"expected {stt['expected']:.1f}", delta_color="off")
    b3.metric("Kupiec p-value", f"{stt['kupiec_p']:.3f}")
    b4.metric("Cond. coverage p-value", f"{stt['cc_p']:.3f}")
    b5.metric("CVaR test p-value", "n/a" if np.isnan(stt["es_p"]) else f"{stt['es_p']:.3f}")

    verdict = lambda p: "n/a (fewer than 5 breaches)" if np.isnan(p) else ("Not rejected" if p > 0.05 else "Rejected")
    tests = pd.DataFrame([
        {"Test": "Kupiec proportion of failures", "Checks": "Breach frequency equals 1 - confidence",
         "Statistic": stt["kupiec_lr"], "p-value": stt["kupiec_p"], "Result (5%)": verdict(stt["kupiec_p"])},
        {"Test": "Christoffersen independence", "Checks": "Breaches are not clustered",
         "Statistic": stt["ind_lr"], "p-value": stt["ind_p"], "Result (5%)": verdict(stt["ind_p"])},
        {"Test": "Conditional coverage", "Checks": "Both of the above jointly",
         "Statistic": stt["cc_lr"], "p-value": stt["cc_p"], "Result (5%)": verdict(stt["cc_p"])},
        {"Test": "CVaR exceedance residuals (McNeil-Frey)", "Checks": "Average loss beyond VaR is not above CVaR",
         "Statistic": stt["es_t"], "p-value": stt["es_p"], "Result (5%)": verdict(stt["es_p"])},
    ]).set_index("Test")
    st.dataframe(tests.style.format({"Statistic": "{:.2f}", "p-value": "{:.3f}"}, na_rep="n/a"), width="stretch")

    extra = []
    if not np.isnan(stt["es_ratio"]):
        extra.append(f"On breach days the realised average loss was {stt['es_ratio']:.2f}x the forecast CVaR "
                     "(close to 1.0 is well calibrated, above 1.0 means CVaR was too low).")
    if stt["zone"]:
        extra.append(f"Basel traffic light (last 250 days at 99%): **{stt['zone'][0]}** "
                     f"({stt['zone'][1]} breaches).")
    if extra:
        st.caption(" ".join(extra))

    st.pyplot(plot_backtest(bt, conf))
    st.caption("A rejection means the model's forecasts disagree with realised outcomes, not that the portfolio "
               "is unsafe. Breach tests have low power at high confidence levels because there are very few "
               "breaches (about 1 in 100 days at 99%). The CVaR test needs at least 5 breaches. "
               "The backtest uses one-day horizons whatever horizon is chosen above.")
