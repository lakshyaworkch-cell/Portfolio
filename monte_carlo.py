"""
Monte Carlo projection of portfolio value for the portfolio app.

Used from app.py:
    from monte_carlo import render_monte_carlo_tab
    render_monte_carlo_tab(active=..., returns=..., portfolios={...}, total=..., rf=...,
                           hist_mu=..., bl_mu=...)

Simulates thousands of possible futures for every portfolio at once (same random shocks for all of
them, so they are comparable) and reports the distribution of outcomes: fan chart, probability of
losing money or reaching a target, expected shortfall of the final value and drawdowns.

Return engines
--------------
* Multivariate Student-t : daily shocks with the historical covariance and fat tails.
                           Volatility is constant over the horizon.
* Block bootstrap        : resamples blocks of consecutive historical days (default 10), which
                           preserves the data's own correlations, fat tails and short-run clustering.
* EGARCH filtered        : each stock follows its own EGARCH volatility process starting from TODAY's
                           conditional volatility; shocks are resampled standardised residuals
                           (whole days, so cross-stock dependence is kept). Volatility clusters and
                           mean-reverts, and the start point reflects the current regime.

Drift (expected return) is a separate choice from the engine, because it is the weakest input:
historical means are very noisy. Options are the historical means, the Black-Litterman posterior
(when computed on its tab), or one common expected return for every stock.

Rebalancing: buy and hold, monthly (every 21 trading days) or daily back to the target weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
PALETTE = ["#ffffff", "#4cc9f0", "#ffd60a", "#ff6b6b", "#b5179e", "#80ed99"]

ENGINES = ["Multivariate Student-t", "Block bootstrap (historical)", "EGARCH filtered (volatility clustering)"]
DRIFTS = ["Historical mean returns", "Black-Litterman posterior returns", "Same expected return for every stock"]
REBALANCING = ["Buy and hold", "Rebalance monthly", "Rebalance daily"]


# --------------------------------------------------------------------------- #
# Simulation core
# --------------------------------------------------------------------------- #
def _make_generator(engine: str, returns: pd.DataFrame, mu_daily: np.ndarray, t_df: float,
                    block: int, egarch_states: dict | None):
    """Return gen(rng, chunk, horizon) -> (chunk, horizon, n) array of daily simple returns."""
    n = returns.shape[1]

    if engine == ENGINES[0]:
        if t_df <= 2:
            raise ValueError("Student-t degrees of freedom must be above 2.")
        cov = returns.cov().values
        w, V = np.linalg.eigh((cov + cov.T) / 2.0)
        L = V * np.sqrt(np.clip(w, 0.0, None))

        def gen(rng, c, h):
            z = rng.standard_normal((c, h, n)) @ L.T
            return mu_daily + z * np.sqrt((t_df - 2.0) / rng.chisquare(t_df, size=(c, h, 1)))

    elif engine == ENGINES[1]:
        R0 = returns.values - returns.values.mean(axis=0)          # zero-mean history; drift added back
        T = len(R0)
        if T <= block:
            raise ValueError("Not enough history for the chosen bootstrap block length.")
        offs = np.arange(block)

        def gen(rng, c, h):
            nb = -(-h // block)
            starts = rng.integers(0, T - block + 1, size=(c, nb))
            idx = (starts[:, :, None] + offs).reshape(c, nb * block)[:, :h]
            return mu_daily + R0[idx]

    else:
        from egarch_model import EGARCHSimulator
        if not egarch_states:
            raise ValueError("EGARCH states are required for the EGARCH engine.")
        sim = EGARCHSimulator({t: egarch_states[t] for t in returns.columns})

        def gen(rng, c, h):
            return sim.simulate(c, h, rng=rng, drift=mu_daily, paths=True)

    return gen


def _value_paths(r: np.ndarray, w: np.ndarray, v0: float, rebalance: str) -> np.ndarray:
    """(chunk, horizon) portfolio value paths from (chunk, horizon, n) daily returns."""
    if rebalance == REBALANCING[2]:                                   # daily
        return v0 * np.cumprod(1.0 + r @ w, axis=1)
    if rebalance == REBALANCING[0]:                                   # buy and hold
        return v0 * (np.cumprod(1.0 + r, axis=1) @ w)
    c, h, _ = r.shape                                                 # monthly
    out = np.empty((c, h))
    start = np.full(c, v0)
    for s in range(0, h, 21):
        blk = r[:, s:s + 21]
        vb = start[:, None] * (np.cumprod(1.0 + blk, axis=1) @ w)
        out[:, s:s + blk.shape[1]] = vb
        start = vb[:, -1]
    return out


def run_monte_carlo(returns: pd.DataFrame, portfolios: dict, start_value: float, horizon_days: int,
                    sims: int, engine: str, drift_annual: pd.Series, rebalance: str,
                    t_df: float = 5.0, block: int = 10, egarch_states: dict | None = None,
                    seed: int = 42, n_points: int = 120, progress=None) -> dict:
    """Simulate every portfolio on the same random paths.

    portfolios: {name: weights Series indexed by ticker}. Returns a dict with
      days      : day numbers of the stored path points
      paths     : {name: (sims, len(days)) value paths (sampled)}
      terminal  : {name: (sims,) final values}
      mdd       : {name: (sims,) maximum drawdown over the path (<= 0)}
    """
    tickers = list(returns.columns)
    n = len(tickers)
    mu_daily = drift_annual.reindex(tickers).astype(float).values / TRADING_DAYS
    gen = _make_generator(engine, returns, mu_daily, t_df, block, egarch_states)
    W = {name: w.reindex(tickers).fillna(0.0).astype(float).values for name, w in portfolios.items()}
    W = {name: w / w.sum() for name, w in W.items()}

    h = int(horizon_days)
    keep = np.unique(np.linspace(0, h - 1, min(h, n_points)).astype(int))
    chunk = int(max(50, min(sims, 6e6 // max(h * n, 1))))
    rng = np.random.default_rng(seed)

    store = {name: {"paths": [], "terminal": [], "mdd": []} for name in W}
    done = 0
    while done < sims:
        c = min(chunk, sims - done)
        r = np.maximum(gen(rng, c, h), -0.99)
        for name, w in W.items():
            v = _value_paths(r, w, start_value, rebalance)
            peak = np.maximum(np.maximum.accumulate(v, axis=1), start_value)
            store[name]["paths"].append(v[:, keep])
            store[name]["terminal"].append(v[:, -1])
            store[name]["mdd"].append((v / peak - 1.0).min(axis=1))
        done += c
        if progress:
            progress(done / sims)

    return {
        "days": keep + 1,
        "paths": {k: np.vstack(v["paths"]) for k, v in store.items()},
        "terminal": {k: np.concatenate(v["terminal"]) for k, v in store.items()},
        "mdd": {k: np.concatenate(v["mdd"]) for k, v in store.items()},
        "start": float(start_value), "horizon": h, "sims": int(sims),
    }


def summarise(res: dict, target_value: float, loss_threshold: float) -> pd.DataFrame:
    """One row per portfolio: distribution of final values, probabilities, tail loss, drawdown."""
    v0, h = res["start"], res["horizon"]
    rows = {}
    for name, term in res["terminal"].items():
        q5 = np.quantile(term, 0.05)
        tail = term[term <= q5]
        mdd = res["mdd"][name]
        rows[name] = {
            "Median final value": float(np.median(term)),
            "Mean final value": float(term.mean()),
            "5th percentile": float(q5),
            "95th percentile": float(np.quantile(term, 0.95)),
            "Median annualised return": float((np.median(term) / v0) ** (TRADING_DAYS / h) - 1.0),
            "Probability of loss": float((term < v0).mean()),
            f"Probability of losing more than {loss_threshold:.0%}": float((term < v0 * (1 - loss_threshold)).mean()),
            "Probability of reaching target": float((term >= target_value).mean()),
            "Expected shortfall (5%) of final value": float(v0 - tail.mean()),
            "Median max drawdown": float(np.median(mdd)),
            "Worst-5% max drawdown": float(np.quantile(mdd, 0.05)),
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def plot_fan(res: dict, name: str, target_value: float | None = None):
    """Percentile bands of simulated portfolio value for one portfolio (dark mode)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    days = np.r_[0, res["days"]]
    paths = np.hstack([np.full((res["paths"][name].shape[0], 1), res["start"]), res["paths"][name]])
    pct = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    x = days / TRADING_DAYS
    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(x, pct[0], pct[4], color="#4cc9f0", alpha=0.18, label="5th to 95th percentile")
        ax.fill_between(x, pct[1], pct[3], color="#4cc9f0", alpha=0.35, label="25th to 75th percentile")
        ax.plot(x, pct[2], color="#ffd60a", lw=2.2, label="Median")
        ax.axhline(res["start"], color=MUTED, lw=1, ls="--", label="Starting value")
        if target_value:
            ax.axhline(target_value, color="#80ed99", lw=1, ls=":", label="Target")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
        ax.set_xlabel("Years")
        ax.set_ylabel("Portfolio value")
        ax.set_title(f"Simulated portfolio value: {name}", fontsize=13, pad=10)
        ax.grid(alpha=0.5)
        leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="upper left")
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()
    return fig


def plot_terminal_distribution(res: dict):
    """Distribution of final portfolio return for every portfolio (dark mode)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    v0 = res["start"]
    allr = np.concatenate([t / v0 - 1.0 for t in res["terminal"].values()])
    lo, hi = np.percentile(allr, [0.5, 99.5])
    bins = np.linspace(lo, hi, 70)
    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(10, 4.4))
        for i, (name, term) in enumerate(res["terminal"].items()):
            ax.hist(term / v0 - 1.0, bins=bins, density=True, histtype="step", lw=1.8,
                    color=PALETTE[i % len(PALETTE)], label=name)
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Total return over the horizon")
        ax.set_ylabel("Density")
        ax.set_title("Distribution of final outcomes", fontsize=13, pad=10)
        ax.grid(alpha=0.5)
        leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Streamlit tab
# --------------------------------------------------------------------------- #
def _signature(tickers: list, total: float, portfolios: dict) -> tuple:
    """Fingerprint of the inputs a saved simulation depends on, to flag stale results."""
    return (tuple(tickers), round(float(total), 2),
            tuple((k, tuple(np.round(v.reindex(tickers).fillna(0.0).values, 6))) for k, v in portfolios.items()))


def render_monte_carlo_tab(active: list, returns: pd.DataFrame, portfolios: dict, total: float,
                           rf: float, hist_mu: pd.Series, bl_mu: pd.Series | None = None):
    """Controls, simulation and results.

    active     : tickers with shares > 0
    returns    : daily simple returns for `active`
    portfolios : {name: weights Series} to compare (your portfolio, optimised portfolios, ...)
    total      : current portfolio value (starting value of every path)
    hist_mu    : annualised historical mean return per stock
    bl_mu      : annualised Black-Litterman posterior total returns, or None if not computed yet
    """
    import streamlit as st
    from egarch_model import cached_fit_states

    usd = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"
    tickers = list(active)

    st.caption("Monte Carlo simulates thousands of possible futures for each portfolio and shows the range of "
               "outcomes, not a single forecast. All portfolios are run on the same random paths, so differences "
               "between them come from their weights, not luck.")

    # ------------------------------------------------------------------ controls
    a1, a2, a3, a4 = st.columns([1.4, 1.2, 2.4, 1.8])
    years = a1.select_slider("Horizon", options=[0.25, 0.5, 1, 2, 3, 5, 10], value=1,
                             format_func=lambda y: f"{y:g} yr", key="mc_years")
    sims = int(a2.selectbox("Simulations", [1000, 2000, 5000, 10000], index=1, key="mc_sims"))
    engine = a3.selectbox("Return model", ENGINES, key="mc_engine")
    rebalance = a4.selectbox("Rebalancing", REBALANCING, key="mc_rebal")
    horizon_days = int(round(years * TRADING_DAYS))

    b1, b2, b3 = st.columns([2.4, 1.4, 1.6])
    drift_options = [d for d in DRIFTS if d != DRIFTS[1] or bl_mu is not None]
    drift_label = b1.selectbox("Expected returns (drift)", drift_options, key="mc_drift",
                               help="The weakest input. Historical means are noisy; the Black-Litterman posterior "
                                    "(from its tab) is steadier.")
    if drift_label == DRIFTS[1]:
        drift = bl_mu.reindex(tickers).astype(float)
    elif drift_label == DRIFTS[2]:
        common = b2.number_input("Expected return (% p.a.)", -20.0, 50.0, 7.0, 0.5, key="mc_common") / 100.0
        drift = pd.Series(common, index=tickers)
    else:
        drift = hist_mu.reindex(tickers).astype(float)
    if bl_mu is None:
        b3.caption("Run the Black-Litterman tab to unlock its posterior returns as a drift option.")

    t_df, egarch_dist, block = 5.0, "t", 10
    if engine == ENGINES[0]:
        t_df = float(b2.slider("Student-t df", 3, 30, 5, key="mc_tdf", help="Lower = fatter tails."))
    elif engine == ENGINES[1]:
        block = int(b2.slider("Bootstrap block (days)", 1, 30, 10, key="mc_block",
                              help="Longer blocks keep more of the data's volatility clustering."))
    else:
        egarch_dist = "t" if b2.selectbox("EGARCH errors", ["Student-t", "Normal"], key="mc_edist") == "Student-t" else "normal"

    e1, e2, e3, e4 = st.columns([1.6, 1.6, 1.2, 1.4], vertical_alignment="bottom")
    target = e1.number_input("Target value ($)", min_value=0.0, value=float(round(total * 1.2, -2) or 1.0),
                             step=1000.0, key="mc_target")
    loss_pct = e2.number_input("Loss threshold (%)", 1.0, 90.0, 20.0, 1.0, key="mc_loss") / 100.0
    seed = int(e3.number_input("Seed", 0, 999999, 42, 1, key="mc_seed"))
    run = e4.button("Run simulation", type="primary", key="mc_run", width="stretch")

    # ------------------------------------------------------------------ run
    if run:
        states = None
        if engine == ENGINES[2]:
            states, failures = cached_fit_states(returns[tickers], egarch_dist)
            if failures:
                st.error("EGARCH could not be estimated for: " +
                         "; ".join(f"{t} ({m})" for t, m in failures.items()) +
                         ". Choose another return model or remove those stocks.")
                return
        bar = st.progress(0.0, text="Simulating...")
        try:
            res = run_monte_carlo(returns[tickers], {k: v.reindex(tickers) for k, v in portfolios.items()},
                                  total, horizon_days, sims, engine, drift, rebalance, t_df, block, states,
                                  seed, progress=lambda f: bar.progress(min(f, 1.0), text="Simulating..."))
        except Exception as e:
            bar.empty()
            st.error(f"Simulation failed: {e}")
            return
        bar.empty()
        st.session_state["mc_result"] = {
            "res": res, "tickers": tickers, "signature": _signature(tickers, total, portfolios),
            "settings": {"engine": engine, "drift": drift_label, "rebalance": rebalance, "years": years,
                         "sims": sims, "mean_drift": float(drift.mean())},
        }

    saved = st.session_state.get("mc_result")
    if not saved or saved["tickers"] != tickers:
        st.info("Choose the settings and click **Run simulation**.")
        return
    res, s = saved["res"], saved["settings"]
    if saved.get("signature") != _signature(tickers, total, portfolios):
        st.warning("Your holdings, prices or portfolios have changed since this simulation was run. "
                   "Click **Run simulation** to refresh it.")
    st.caption(f"Last run: {s['sims']:,} paths over {s['years']:g} year(s) · {s['engine']} · drift: {s['drift']} "
               f"(average {s['mean_drift']:.1%} a year) · {s['rebalance'].lower()}. "
               "Change a setting and click Run to refresh; the target and loss threshold below update instantly.")

    summary = summarise(res, target, loss_pct)

    # ------------------------------------------------------------------ results
    names = list(res["terminal"])
    chosen = st.selectbox("Portfolio to inspect", names, key="mc_view")
    row = summary.loc[chosen]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Median final value", usd(row["Median final value"]),
              f"{row['Median final value'] / res['start'] - 1:+.1%}", delta_color="off")
    k2.metric("5th to 95th percentile", f"{usd(row['5th percentile'])} to {usd(row['95th percentile'])}")
    k3.metric("Probability of loss", f"{row['Probability of loss']:.1%}")
    k4.metric("Probability of reaching target", f"{row['Probability of reaching target']:.1%}")

    st.pyplot(plot_fan(res, chosen, target if target > 0 else None))

    st.markdown("**All portfolios side by side**")
    fmt = {c: usd for c in ["Median final value", "Mean final value", "5th percentile", "95th percentile",
                            "Expected shortfall (5%) of final value"]}
    fmt.update({c: "{:.1%}" for c in summary.columns if c not in fmt})
    st.dataframe(summary.style.format(fmt), width="stretch")
    st.caption("Expected shortfall (5%) is the average loss, in dollars, across the worst 5% of simulated outcomes. "
               "Max drawdown is the largest peak-to-trough fall along a path; 'worst-5%' is the 5th percentile of it.")

    st.pyplot(plot_terminal_distribution(res))

    with st.expander("How to read this and its limits"):
        st.markdown(
            "- **It is not a forecast.** It shows what happens if returns keep behaving the way the chosen model "
            "assumes. The drift (expected return) drives the median; it is the least reliable input.\n"
            "- **Student-t** has fat tails but constant volatility. **Bootstrap** replays real history in blocks, so "
            "it only contains events that already happened. **EGARCH** starts from today's volatility and lets it "
            "cluster and fade, so a calm or stressed start shows up in the first months.\n"
            "- **Rebalancing** matters over long horizons: buy and hold lets winners grow, daily rebalancing holds "
            "the weights fixed (and ignores transaction costs).\n"
            "- Taxes, costs, dividends beyond adjusted prices and changes in correlation during crises are not modelled."
        )
