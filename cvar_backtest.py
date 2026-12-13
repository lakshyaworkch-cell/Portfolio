"""
CVaR (Expected Shortfall) analysis and backtesting for the portfolio app.

Used from app.py:
    from cvar_backtest import render_cvar_tab
    render_cvar_tab(active=active, returns=returns[active], values=val_now, total=total)

CVaR(c) is the average loss on the days when the loss is at least as large as VaR(c).

Four estimators:
  * parametric (normal, zero mean):  VaR = z * sd,  CVaR = phi(z) / (1 - c) * sd
    Both scale with sqrt(horizon).
  * historical simulation: the empirical quantile / tail mean of portfolio P&L, using
    overlapping h-day sums for horizons longer than one day.
  * Monte Carlo (Student-t): simulated daily returns from a multivariate Student-t with the
    sample covariance (zero mean), summed over the horizon. Fat tails, constant volatility.
  * EGARCH filtered simulation: each stock gets its own EGARCH(1,1,1) volatility process, started
    from TODAY's conditional volatility. Shocks are resampled standardised residuals (whole days,
    so correlations and fat tails of the data are kept). Risk reflects the current volatility
    regime instead of the sample average.

CVaR is homogeneous of degree one in the position vector, so the Euler decomposition holds:
    Component CVaR_i = x_i * dCVaR/dx_i   and   sum_i Component CVaR_i = Portfolio CVaR.
  parametric : Component_i = x_i * k * (S x)_i / sqrt(x'Sx),  k = phi(z)/(1-c) * sqrt(h)
  scenario methods (historical / Monte Carlo / EGARCH):
               Component_i = -x_i * mean(r_i on the portfolio's tail scenarios)

The backtest can use the parametric, historical or EGARCH forecaster.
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

METHODS = {
    "Parametric (normal)": "parametric",
    "Historical simulation": "historical",
    "Monte Carlo (Student-t)": "montecarlo",
    "EGARCH filtered simulation": "egarch",
}
BACKTEST_METHODS = {
    "Parametric (normal)": "parametric",
    "Historical simulation": "historical",
    "EGARCH (conditional volatility)": "egarch",
}
METHOD_SHORT = {"parametric": "Parametric", "historical": "Historical",
                "montecarlo": "Monte Carlo (t)", "egarch": "EGARCH"}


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


def simulate_student_t(cov_daily: np.ndarray, horizon: int, sims: int, df: float = 5.0,
                       seed: int = 42, chunk_elems: float = 4e6) -> np.ndarray:
    """Zero-mean multivariate Student-t, summed over `horizon` days -> (sims, n) horizon returns.

    Each day's shock is Z * sqrt((df - 2) / W) with Z ~ N(0, cov) and W ~ chi-square(df), so the
    daily covariance equals `cov_daily` exactly while the tails are fatter than normal.
    One W is shared by all stocks on a given day, which makes the tails move together.
    """
    if df <= 2:
        raise ValueError("Student-t degrees of freedom must be above 2.")
    n = cov_daily.shape[0]
    w, V = np.linalg.eigh((cov_daily + cov_daily.T) / 2.0)
    L = V * np.sqrt(np.clip(w, 0.0, None))              # robust to a non-positive-definite covariance
    rng = np.random.default_rng(seed)
    out = np.zeros((sims, n))
    step = max(100, int(chunk_elems // max(horizon * n, 1)))
    done = 0
    while done < sims:
        c = min(step, sims - done)
        z = rng.standard_normal((c, horizon, n)) @ L.T
        x = z * np.sqrt((df - 2.0) / rng.chisquare(df, size=(c, horizon, 1)))
        out[done:done + c] = np.maximum(x, -0.99).sum(axis=1)
        done += c
    return out


# --------------------------------------------------------------------------- #
# CVaR analysis
# --------------------------------------------------------------------------- #
def _scenario_risk(R: np.ndarray, x: np.ndarray, confidence: float) -> dict:
    """VaR, CVaR and the position-level decomposition from a (scenarios x stocks) return matrix."""
    n = len(x)
    pnl = R @ x
    port_var, port_cvar, tail = _hist_tail(pnl, confidence)
    component = -x * R[tail].mean(axis=0)                # sums exactly to port_cvar
    return {
        "var": port_var, "cvar": port_cvar,
        "marginal": component / x,
        "component": component,
        "standalone": np.array([_hist_tail(x[i] * R[:, i], confidence)[1] for i in range(n)]),
        "incremental": np.array([
            port_cvar - (_hist_tail(pnl - x[i] * R[:, i], confidence)[1] if n > 1 else 0.0)
            for i in range(n)
        ]),
        "n_obs": int(len(R)),
    }


def risk_analysis(returns: pd.DataFrame, values: pd.Series, confidence: float = 0.95,
                  horizon: int = 1, method: str = "parametric", sims: int = 20000,
                  t_df: float = 5.0, seed: int = 42, egarch_states: dict | None = None) -> dict:
    """Portfolio CVaR (plus VaR for reference) and its decomposition by position.

    values = dollar value of each position (x). Returns the table described in the module docstring:
      Marginal CVaR    : $ of CVaR per extra $1 in the stock (shown per $1,000)
      Component CVaR   : x_i * marginal; adds up exactly to Portfolio CVaR
      Incremental CVaR : CVaR(all) - CVaR(all except i)
      Standalone CVaR  : CVaR of the position held alone

    method = parametric | historical | montecarlo | egarch.
    egarch_states = {ticker: fit_egarch_state(...)}, required for method="egarch".
    """
    tickers = list(values.index)
    x = values.values.astype(float)
    n = len(x)
    extra = {}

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
    else:
        if method == "historical":
            R = returns[tickers]
            if horizon > 1:
                R = R.rolling(horizon).sum().dropna()    # overlapping h-day returns
            R = R.values
            if len(R) < 50:
                raise ValueError("Not enough history for a historical-simulation estimate.")
        elif method == "montecarlo":
            R = simulate_student_t(returns[tickers].cov().values, horizon, int(sims), t_df, seed)
        elif method == "egarch":
            if not egarch_states:
                raise ValueError("EGARCH states are required for the EGARCH method.")
            from egarch_model import EGARCHSimulator
            sim = EGARCHSimulator({t: egarch_states[t] for t in tickers})
            R = sim.simulate(int(sims), horizon, seed=seed)
            extra["egarch_table"] = pd.DataFrame({
                "Sample volatility": [egarch_states[t]["sample_vol_annual"] for t in tickers],
                "EGARCH volatility, next day": [egarch_states[t]["next_vol_annual"] for t in tickers],
            }, index=tickers).assign(**{"Ratio": lambda d: d.iloc[:, 1] / d.iloc[:, 0]})
        else:
            raise ValueError(f"Unknown method: {method}")

        s = _scenario_risk(R, x, confidence)
        port_var, port_cvar = s["var"], s["cvar"]
        marginal, component = s["marginal"], s["component"]
        standalone, incremental, n_obs = s["standalone"], s["incremental"], s["n_obs"]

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
        **extra,
    }


# --------------------------------------------------------------------------- #
# Backtesting
# --------------------------------------------------------------------------- #
def backtest_risk(port_ret: pd.Series, confidence: float = 0.95, window: int = 250,
                  method: str = "parametric", refit_every: int = 20,
                  egarch_dist: str = "t") -> pd.DataFrame:
    """Rolling one-day-ahead VaR / CVaR forecasts versus realised portfolio returns.

    The forecast for day t uses only returns up to t-1 (no look-ahead). For parametric and
    historical forecasts that is the trailing `window`; for EGARCH the model is re-estimated on the
    trailing `window` every `refit_every` days and its volatility is updated daily in between.
    Returns a frame indexed by date with realised return, VaR, CVaR (as positive return-losses),
    the forecast volatility (sigma) and a breach flag (loss > VaR).
    """
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.stats import norm

    r = port_ret.values.astype(float)
    if len(r) < window + 60:
        raise ValueError(f"Need at least {window + 60} daily returns for a {window}-day window "
                         f"(have {len(r)}). Shorten the window or lengthen the history.")
    realised = r[window:]

    if method == "egarch":
        from egarch_model import egarch_risk_forecast
        fc = egarch_risk_forecast(r, confidence, window, refit_every, egarch_dist)
        var, cvar, sigma = fc["var"].to_numpy(), fc["cvar"].to_numpy(), fc["sigma"].to_numpy()
    else:
        W = sliding_window_view(r, window)[:-1]      # row i = returns i .. i+window-1, forecasts day i+window
        sigma = np.sqrt((W ** 2).mean(axis=1))       # zero-mean volatility, matches the parametric model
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
            raise ValueError(f"Unknown backtest method: {method}")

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
    from egarch_model import cached_fit_states as cached_states

    usd = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"

    @st.cache_data(show_spinner="Running the backtest (EGARCH is re-estimated periodically)...", ttl=3600)
    def cached_backtest(pr: pd.Series, conf_: float, win: int, meth: str, refit: int, dist: str):
        return backtest_risk(pr, conf_, win, meth, refit, dist)

    st.caption("CVaR (Expected Shortfall) is the average loss on the days when the loss is at least as large "
               "as the VaR threshold. It answers 'how bad is it when it is bad?' and, unlike VaR, it "
               "reflects the shape of the tail and is sub-additive. Positions use your shares and the "
               "price snapshot.")

    c1, c2, c3, _ = st.columns([1.2, 1.2, 2.2, 2.6])
    conf = c1.selectbox("Confidence level", [0.90, 0.95, 0.975, 0.99], index=1,
                        format_func=lambda c: f"{c:.1%}".replace(".0%", "%"), key="cvar_conf")
    horizon = int(c2.number_input("Horizon (days)", min_value=1, max_value=30, value=1, step=1, key="cvar_h"))
    method_label = c3.selectbox("Method", list(METHODS), key="cvar_method")
    method = METHODS[method_label]

    sims, t_df, egarch_dist = 20000, 5.0, "t"
    if method in ("montecarlo", "egarch"):
        m1, m2, m3, _ = st.columns([1.2, 1.2, 2.2, 2.6])
        sims = int(m1.selectbox("Simulations", [5000, 10000, 20000, 50000], index=2, key="cvar_sims"))
        if method == "montecarlo":
            t_df = float(m2.slider("Student-t degrees of freedom", 3, 30, 5, key="cvar_tdf",
                                   help="Lower = fatter tails. 4-6 is typical for daily stock returns."))
        else:
            dist_label = m2.selectbox("EGARCH errors", ["Student-t", "Normal"], key="cvar_egarch_dist")
            egarch_dist = "t" if dist_label == "Student-t" else "normal"

    states = None
    if method == "egarch" or st.session_state.get("cvar_compare_all"):
        states, failures = cached_states(returns[active], egarch_dist)
        if failures:
            st.error("EGARCH could not be estimated for: " +
                     "; ".join(f"{t} ({m})" for t, m in failures.items()) +
                     ". Choose another method or remove those stocks.")
            if method == "egarch":
                return
            states = None

    def run(meth):
        return risk_analysis(returns, values, conf, horizon, meth, sims=sims, t_df=t_df, egarch_states=states)

    try:
        rk = run(method)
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
    elif method == "montecarlo":
        note += (f"Based on {rk['n_obs']:,} simulated {horizon}-day outcomes from a multivariate Student-t "
                 f"({t_df:.0f} degrees of freedom) with the sample covariance and zero mean. "
                 "Fat tails, but volatility is held at its historical average.")
    elif method == "egarch":
        note += (f"Based on {rk['n_obs']:,} simulated {horizon}-day outcomes. Each stock's volatility follows its own "
                 "EGARCH model starting from today's level; shocks are resampled standardised residuals, so "
                 "correlations and fat tails come from the data. Zero drift.")
    else:
        note += "Assumes normally distributed returns with zero mean, which understates fat tails."
    st.caption(note)

    if method == "egarch" and "egarch_table" in rk:
        with st.expander("Volatility regime: EGARCH vs sample average", expanded=False):
            st.dataframe(rk["egarch_table"].style.format({"Sample volatility": "{:.1%}",
                                                          "EGARCH volatility, next day": "{:.1%}",
                                                          "Ratio": "{:.2f}x"}), width="stretch")
            st.caption("A ratio above 1 means the stock is in a more volatile stretch than its average, so the "
                       "EGARCH CVaR will be higher than the historical or parametric figure. Below 1 means calmer "
                       "than average. Volatility then drifts back toward its long-run level over the horizon.")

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

    # ------------------------------------------------------------ Compare methods
    with st.expander("Compare all four methods", expanded=False):
        st.caption("Same confidence level and horizon, all four estimators side by side. The EGARCH row fits one "
                   "model per stock the first time (then it is cached).")
        if st.checkbox("Run comparison", key="cvar_compare_all"):
            if states is None:
                states, failures = cached_states(returns[active], egarch_dist)
            rows = {}
            for label, m in METHODS.items():
                try:
                    r_ = risk_analysis(returns, values, conf, horizon, m, sims=sims, t_df=t_df,
                                       egarch_states=states if m == "egarch" else None)
                    rows[label] = {"VaR ($)": r_["portfolio_var"], "CVaR ($)": r_["portfolio_cvar"],
                                   "CVaR % of value": r_["portfolio_cvar"] / total,
                                   "CVaR / VaR": r_["portfolio_cvar"] / r_["portfolio_var"]
                                   if r_["portfolio_var"] > 0 else np.nan}
                except Exception as e:
                    rows[label] = {"VaR ($)": np.nan, "CVaR ($)": np.nan, "CVaR % of value": np.nan,
                                   "CVaR / VaR": np.nan}
                    st.warning(f"{label}: {e}")
            st.dataframe(pd.DataFrame(rows).T.style.format(
                {"VaR ($)": usd, "CVaR ($)": usd, "CVaR % of value": "{:.2%}", "CVaR / VaR": "{:.2f}"},
                na_rep="n/a"), width="stretch")

    # ------------------------------------------------------------------ Backtest
    st.divider()
    st.subheader("Backtest")
    st.caption("Rolling one-day-ahead forecasts: each day's VaR and CVaR use only information available "
               "before that day, then are compared with the day's realised portfolio return. The test portfolio "
               "holds today's weights constant over the whole history (a hypothetical backtest), at the "
               "confidence level chosen above.")

    default_bt = {"parametric": 0, "historical": 1, "montecarlo": 0, "egarch": 2}[method]
    b_c1, b_c2, _ = st.columns([2.2, 2, 3])
    bt_label = b_c1.selectbox("Backtest forecaster", list(BACKTEST_METHODS), index=default_bt,
                              key=f"bt_method_{method}")
    bt_method = BACKTEST_METHODS[bt_label]
    refit = 20
    if bt_method == "egarch":
        refit = int(b_c2.slider("Re-estimate EGARCH every (days)", 5, 60, 20, 5, key="bt_refit",
                                help="The model is refitted on the trailing window this often; in between its "
                                     "volatility is updated daily with the realised return."))

    max_win = max(60, len(returns) - 120)
    default_win = int(min(500 if bt_method == "egarch" else 250, max_win))
    window = int(st.slider("Estimation window (trading days)", 60, max(max_win, 61), max(default_win, 60),
                           10, key=f"bt_window_{bt_method}"))
    if bt_method == "egarch" and window < 150:
        st.info("EGARCH needs at least 150 days of estimation data, so a 150-day window is used.")
        window = 150
    elif bt_method == "egarch" and window < 500:
        st.caption("EGARCH is re-estimated on this window, and its persistence parameter is noisy on short "
                   "samples, which tends to produce too many breaches. 500 days or more is recommended "
                   "(raise 'Years of history' in the sidebar if the slider cannot go that high).")

    w = (values / values.sum()).reindex(active)
    port_ret = (returns[active] @ w.values).dropna()
    try:
        bt = cached_backtest(port_ret, conf, window, bt_method, refit, egarch_dist)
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

    st.pyplot(plot_backtest(bt, conf, f"Backtest ({bt_label}): realised returns vs VaR / CVaR forecasts"))
    st.caption("A rejection means the model's forecasts disagree with realised outcomes, not that the portfolio "
               "is unsafe. Breach tests have low power at high confidence levels because there are very few "
               "breaches (about 1 in 100 days at 99%). The CVaR test needs at least 5 breaches. "
               "The backtest uses one-day horizons whatever horizon is chosen above. Conditional (EGARCH) "
               "forecasts typically cluster breaches less than the parametric and historical ones, which "
               "react slowly to a change in volatility.")
