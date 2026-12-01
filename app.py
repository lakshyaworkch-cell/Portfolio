"""
Modern Portfolio Theory (MPT) analysis.

Reads holdings from data/portfolio.csv (no hardcoded portfolio), pulls historical
prices, and computes:
  - annualised returns, volatility, covariance and correlation
  - your current portfolio's risk/return/Sharpe
  - minimum-variance and maximum-Sharpe (tangency) portfolios (long-only)
  - the efficient frontier + Monte Carlo random portfolios
  - suggested rebalancing vs. your current weights

Usage:
    python app.py
    python app.py --years 5 --rf 0.04 --max-weight 0.30 --save
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "portfolio.csv"

# Dark theme palette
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


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_portfolio(path: str | Path = DEFAULT_PORTFOLIO) -> pd.DataFrame:
    """Load holdings and compute market value, weight and gain per position."""
    df = pd.read_csv(path)
    df["ticker"] = df["ticker"].str.strip().str.upper()
    df["market_value"] = df["shares"] * df["current_price"]
    df["cost_basis"] = df["shares"] * df["purchase_price"]
    df["gain"] = df["market_value"] - df["cost_basis"]
    df["gain_pct"] = df["gain"] / df["cost_basis"]
    df["weight"] = df["market_value"] / df["market_value"].sum()
    return df.set_index("ticker")


def fetch_prices(tickers, years: int = 5) -> pd.DataFrame:
    """Download adjusted close prices. Tickers with no data are dropped from the result."""
    import yfinance as yf

    tickers = list(tickers)
    prices = yf.download(tickers, period=f"{years}y", auto_adjust=True, progress=False)["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    return prices.dropna(axis=1, how="all")


def prices_to_returns(prices: pd.DataFrame, tickers) -> pd.DataFrame:
    """Daily simple returns over the window where ALL given tickers have data."""
    p = prices[list(tickers)].dropna(how="all").ffill().dropna()
    return p.pct_change().dropna()


def fetch_returns(tickers: list[str], years: int = 5) -> pd.DataFrame:
    """Download adjusted close prices and return daily simple returns."""
    return prices_to_returns(fetch_prices(tickers, years), tickers)


def holdings_from_shares(shares: pd.Series, price: pd.Series, company: pd.Series,
                         purchase: pd.Series) -> pd.DataFrame:
    """Holdings table from share counts: value = shares x latest price, weight = share of the total."""
    df = pd.DataFrame({"company": company, "shares": shares, "purchase_price": purchase,
                       "current_price": price})
    df["market_value"] = df["shares"] * df["current_price"]
    df["cost_basis"] = df["shares"] * df["purchase_price"]
    df["gain"] = df["market_value"] - df["cost_basis"]
    df["gain_pct"] = (df["gain"] / df["cost_basis"]).fillna(0.0)
    df["weight"] = df["market_value"] / df["market_value"].sum()
    df.index.name = "ticker"
    return df[["company", "shares", "purchase_price", "current_price", "market_value",
               "cost_basis", "gain", "gain_pct", "weight"]]


# --------------------------------------------------------------------------- #
# Core MPT maths
# --------------------------------------------------------------------------- #
def annual_stats(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    mu = returns.mean() * TRADING_DAYS
    cov = returns.cov() * TRADING_DAYS
    return mu, cov


def portfolio_perf(w: np.ndarray, mu: pd.Series, cov: pd.DataFrame, rf: float):
    ret = float(w @ mu.values)
    vol = float(np.sqrt(w @ cov.values @ w))
    sharpe = (ret - rf) / vol if vol > 0 else np.nan
    return ret, vol, sharpe


def _optimise(objective, n, bounds, constraints, w0=None):
    w0 = np.repeat(1 / n, n) if w0 is None else w0
    res = minimize(
        objective, w0, method="SLSQP", bounds=bounds, constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(f"Optimisation failed: {res.message}")
    return res.x


def min_variance(mu, cov, max_weight=1.0):
    n = len(mu)
    return _optimise(
        lambda w: w @ cov.values @ w, n, [(0, max_weight)] * n,
        [{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )


def max_sharpe(mu, cov, rf, max_weight=1.0):
    n = len(mu)
    return _optimise(
        lambda w: -portfolio_perf(w, mu, cov, rf)[2], n, [(0, max_weight)] * n,
        [{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )


def efficient_frontier(mu, cov, max_weight=1.0, points=40) -> pd.DataFrame:
    n = len(mu)
    w_min = min_variance(mu, cov, max_weight)
    lo = float(w_min @ mu.values)
    hi = float(mu.max()) if max_weight >= 1 else lo + (mu.max() - lo) * 0.9
    rows = []
    for target in np.linspace(lo, hi, points):
        cons = [
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w, t=target: w @ mu.values - t},
        ]
        try:
            w = _optimise(lambda w: w @ cov.values @ w, n, [(0, max_weight)] * n, cons, w_min)
        except RuntimeError:
            continue
        rows.append({"return": target, "volatility": float(np.sqrt(w @ cov.values @ w))})
    return pd.DataFrame(rows)


def random_portfolios(mu, cov, rf, n_sims=10_000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(mu)), n_sims)
    ret = w @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov.values, w))
    return pd.DataFrame({"return": ret, "volatility": vol, "sharpe": (ret - rf) / vol})


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def var_analysis(returns: pd.DataFrame, values: pd.Series, confidence: float = 0.95,
                 horizon: int = 1) -> dict:
    """Parametric (variance-covariance, zero-mean) VaR and its decomposition.

    values = dollar value of each position. With x = dollar positions and S = daily covariance:
      Portfolio VaR   = z * sqrt(x'Sx)                 (z includes sqrt(horizon))
      Marginal VaR_i  = z * (Sx)_i / sqrt(x'Sx)        ($ of VaR per extra $1 in stock i)
      Component VaR_i = x_i * Marginal VaR_i           (sums exactly to Portfolio VaR)
      Incremental VaR_i = VaR(all) - VaR(all except i) (exact effect of the whole position)
    """
    from scipy.stats import norm

    tickers = list(values.index)
    x = values.values.astype(float)
    cov = returns[tickers].cov().values  # daily
    z = float(norm.ppf(confidence) * np.sqrt(horizon))

    def var_of(vec, sub_cov):
        return z * float(np.sqrt(max(vec @ sub_cov @ vec, 0.0)))

    port_var = var_of(x, cov)
    risk = port_var / z if z else 0.0  # sqrt(x'Sx)
    marginal = z * (cov @ x) / risk if risk > 0 else np.zeros(len(x))
    component = x * marginal
    standalone = z * np.sqrt(np.diag(cov)) * x
    incremental = np.array([
        port_var - (var_of(x[np.arange(len(x)) != i], cov[np.ix_(np.arange(len(x)) != i, np.arange(len(x)) != i)])
                    if len(x) > 1 else 0.0)
        for i in range(len(x))
    ])
    table = pd.DataFrame({
        "Value ($)": x,
        "Weight": x / x.sum(),
        "Marginal VaR (per $1,000)": marginal * 1000,
        "Component VaR ($)": component,
        "% of VaR": component / port_var if port_var > 0 else 0.0,
        "Incremental VaR ($)": incremental,
        "Standalone VaR ($)": standalone,
    }, index=tickers)
    return {
        "table": table,
        "portfolio_var": port_var,
        "standalone_sum": float(standalone.sum()),
        "diversification_benefit": float(standalone.sum() - port_var),
        "z": z,
    }


def run_analysis(
    portfolio_path=DEFAULT_PORTFOLIO, years=5, rf=0.04, max_weight=1.0, returns=None,
    holdings=None, label="Current",
) -> dict:
    if holdings is None:
        holdings = load_portfolio(portfolio_path)
    tickers = holdings.index.tolist()
    if returns is None:
        returns = fetch_returns(tickers, years)
    mu, cov = annual_stats(returns[tickers])

    w_cur = holdings["weight"].reindex(tickers).values
    w_min = min_variance(mu, cov, max_weight)
    w_sharpe = max_sharpe(mu, cov, rf, max_weight)

    summary = pd.DataFrame(
        {
            label: portfolio_perf(w_cur, mu, cov, rf),
            "Min Variance": portfolio_perf(w_min, mu, cov, rf),
            "Max Sharpe": portfolio_perf(w_sharpe, mu, cov, rf),
        },
        index=["Return", "Volatility", "Sharpe"],
    ).T

    weights = pd.DataFrame(
        {label: w_cur, "Min Variance": w_min, "Max Sharpe": w_sharpe}, index=tickers
    )
    total_value = holdings["market_value"].sum()
    weights["Rebalance to Max Sharpe ($)"] = (weights["Max Sharpe"] - weights[label]) * total_value

    return {
        "holdings": holdings,
        "returns": returns,
        "mu": mu,
        "cov": cov,
        "corr": returns[tickers].corr(),
        "summary": summary,
        "weights": weights,
        "frontier": efficient_frontier(mu, cov, max_weight),
        "random": random_portfolios(mu, cov, rf),
        "rf": rf,
        "label": label,
    }


def format_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return/Volatility as %, Sharpe as a plain ratio."""
    out = df.copy()
    out["Return"] = out["Return"].map("{:.1%}".format)
    out["Volatility"] = out["Volatility"].map("{:.1%}".format)
    out["Sharpe"] = out["Sharpe"].map("{:.2f}".format)
    return out


def format_weights(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in [c for c in out.columns if not c.startswith("Rebalance")]:
        out[c] = out[c].map("{:.1%}".format)
    out["Rebalance to Max Sharpe ($)"] = out["Rebalance to Max Sharpe ($)"].map(lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}")
    return out


def plot_results(res: dict, save: bool = False, extra: dict | None = None):
    """Efficient frontier chart in dark mode with light, readable text."""
    import matplotlib.pyplot as plt

    rc = DARK_RC
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(11, 7))

        r = res["random"]
        sc = ax.scatter(r["volatility"], r["return"], c=r["sharpe"], cmap="plasma", s=6, alpha=0.55)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Sharpe ratio", color=TEXT)
        cbar.ax.tick_params(colors=MUTED)
        cbar.outline.set_edgecolor(GRID)

        f = res["frontier"]
        ax.plot(f["volatility"], f["return"], color="#ff6b6b", lw=2.5, label="Efficient frontier")

        s = res["summary"]
        styles = [
            (res.get("label", "Current"), "o", "#ffffff", 100),
            ("Min Variance", "D", "#4cc9f0", 100),
            ("Max Sharpe", "*", "#ffd60a", 300),
        ]
        for name, marker, colour, size in styles:
            ax.scatter(s.loc[name, "Volatility"], s.loc[name, "Return"], marker=marker,
                       c=colour, s=size, edgecolors=BG, linewidths=1.2, label=name, zorder=5)

        for name, (x, y) in (extra or {}).items():
            ax.scatter(x, y, marker="^", c="#ff9f1c", s=130, edgecolors=BG,
                       linewidths=1.2, label=name, zorder=5)

        for t in res["mu"].index:
            vol = np.sqrt(res["cov"].loc[t, t])
            ax.scatter(vol, res["mu"][t], marker="x", c=MUTED, s=35)
            ax.annotate(t, (vol, res["mu"][t]), fontsize=9, color=TEXT,
                        xytext=(5, 5), textcoords="offset points")

        from matplotlib.ticker import PercentFormatter
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Annualised volatility (%)")
        ax.set_ylabel("Annualised return (%)")
        ax.set_title("Modern Portfolio Theory: Efficient Frontier", fontsize=14, pad=12)
        ax.grid(alpha=0.5)
        leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="best")
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()

        if save:
            Path("outputs").mkdir(exist_ok=True)
            fig.savefig("outputs/efficient_frontier.png", dpi=150)
    return fig


def plot_var_contribution(table: pd.DataFrame):
    """Share of portfolio value vs share of portfolio VaR for each stock (dark mode)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        x, wd = np.arange(len(table)), 0.4
        ax.bar(x - wd / 2, table["Weight"] * 100, wd, color="#4cc9f0", label="Share of portfolio value")
        ax.bar(x + wd / 2, table["% of VaR"] * 100, wd, color="#ff6b6b", label="Share of portfolio VaR")
        ax.set_xticks(x)
        ax.set_xticklabels(table.index)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_ylabel("Share of total (%)")
        ax.set_title("Where the risk comes from: value vs VaR contribution", fontsize=13, pad=10)
        ax.grid(axis="y", alpha=0.5)
        leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description="MPT portfolio analysis")
    p.add_argument("--portfolio", default=str(DEFAULT_PORTFOLIO))
    p.add_argument("--years", type=int, default=5)
    p.add_argument("--rf", type=float, default=0.04, help="annual risk-free rate")
    p.add_argument("--max-weight", type=float, default=1.0, help="cap per stock, e.g. 0.30")
    p.add_argument("--save", action="store_true", help="save chart + CSVs to outputs/")
    a = p.parse_args()

    res = run_analysis(a.portfolio, a.years, a.rf, a.max_weight)
    print("\n=== Portfolio comparison ===\n", format_summary(res["summary"]))
    print("\n=== Weights ===\n", format_weights(res["weights"]))
    print("\n=== Correlation ===\n", res["corr"].round(2))

    if a.save:
        Path("outputs").mkdir(exist_ok=True)
        res["summary"].to_csv("outputs/summary.csv")
        res["weights"].to_csv("outputs/weights.csv")
    import matplotlib.pyplot as plt
    plot_results(res, save=a.save)
    plt.show()


# --------------------------------------------------------------------------- #
# Streamlit page (used automatically when run with `streamlit run app.py`)
# --------------------------------------------------------------------------- #
def run_streamlit():
    import re
    import streamlit as st
    from factor_based import (fetch_asset_returns, fetch_factor_returns, estimate_factor_exposures,
                              portfolio_factor_exposure, factor_attribution,
                              construct_factor_portfolio, STYLE_FACTORS)

    st.set_page_config(page_title="Portfolio MPT Analysis", layout="wide")
    st.title("Portfolio Analysis: Modern Portfolio Theory")

    st.sidebar.header("Settings")
    years = st.sidebar.slider("Years of history", 1, 10, 5)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.04, 0.005, format="%.3f")
    max_w = st.sidebar.slider("Max weight per stock", 0.10, 1.00, 0.30, 0.05)

    usd = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"

    # ---- Original portfolio (from data/portfolio.csv) ----
    st.caption(f"Portfolio file: `{DEFAULT_PORTFOLIO}`")
    if not DEFAULT_PORTFOLIO.exists():
        st.error("data/portfolio.csv was not found. Create a folder named `data` next to app.py "
                 "and put portfolio.csv inside it.")
        st.stop()
    try:
        orig = load_portfolio()
    except Exception as e:
        st.error(f"portfolio.csv could not be read (is it empty or missing columns?): {e}")
        st.stop()

    st.subheader("Original portfolio (from your CSV)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Market value (CSV prices)", f"${orig['market_value'].sum():,.0f}")
    c2.metric("Total gain", f"${orig['gain'].sum():,.0f}")
    c3.metric("Largest position", f"{orig['weight'].idxmax()} ({orig['weight'].max():.0%})")
    st.dataframe(
        orig[["company", "shares", "purchase_price", "current_price", "market_value", "gain_pct", "weight"]]
        .style.format({"purchase_price": "${:,.2f}", "current_price": "${:,.2f}",
                       "market_value": "${:,.0f}", "gain_pct": "{:.0%}", "weight": "{:.1%}"}),
        width="stretch",
    )

    # ---- Build your portfolio ----
    st.subheader("Build your portfolio")
    st.caption("Add a stock with its number of shares. Change shares in the table, or tick Remove on any stock, "
               "including ones you just added. Each position is valued at the latest price.")
    st.session_state.setdefault("added", {})

    def add_stock():
        t = st.session_state.get("new_ticker", "").strip().upper()
        qty = float(st.session_state.get("new_qty", 10.0))
        added_now = st.session_state["added"]
        if not re.fullmatch(r"[A-Z0-9.\-]{1,10}", t):
            st.session_state["add_msg"] = ("warning", "Enter a valid ticker, for example NVDA.")
        elif t in orig.index:
            st.session_state["add_msg"] = ("info", f"{t} is already in your portfolio. Change its shares in the table below.")
        elif t in added_now:
            st.session_state["add_msg"] = ("info", f"{t} is already added. Change its shares or untick Remove in the table below.")
        else:
            added_now[t] = qty
            st.session_state["new_ticker"] = ""

    def clear_added():
        st.session_state["added"] = {}

    a1, a2, a3, a4 = st.columns([1.2, 1.2, 1, 3], vertical_alignment="bottom")
    a1.text_input("Ticker", key="new_ticker", placeholder="e.g. NVDA", max_chars=10)
    a2.number_input("Shares", min_value=1.0, value=10.0, step=1.0, format="%g", key="new_qty")
    a3.button("Add stock", on_click=add_stock, key="add_btn")
    if st.session_state["added"]:
        a4.button("Clear added stocks", on_click=clear_added, key="clear_btn")
    msg = st.session_state.pop("add_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])

    @st.cache_data(show_spinner=False, ttl=3600)
    def get_prices(tickers: tuple, yrs: int) -> pd.DataFrame:
        return fetch_prices(list(tickers), yrs)

    try:
        with st.spinner("Downloading price history from Yahoo Finance (can take up to a minute)..."):
            prices = get_prices(tuple(list(orig.index) + list(st.session_state["added"])), years)
    except Exception as e:
        st.error("Price download failed, so the latest prices and MPT results can't be calculated.")
        st.exception(e)
        st.info("Yahoo Finance sometimes rate-limits cloud servers. Wait a minute and use "
                "**Rerun** from the menu (top right).")
        st.stop()

    bad = [t for t in st.session_state["added"] if t not in prices.columns]
    for t in bad:
        st.session_state["added"].pop(t, None)
    if bad:
        st.warning(f"No price data found for: {', '.join(bad)}. They were not added.")
    gone = [t for t in orig.index if t not in prices.columns]
    if gone:
        st.error(f"No price data came back for your holdings: {', '.join(gone)}. Try Rerun.")
        st.stop()

    added = dict(st.session_state["added"])
    all_t = list(orig.index) + list(added)
    prices_ff = prices.ffill()
    latest = prices_ff.iloc[-1]

    def px(t):
        v = latest.get(t)
        return float(v) if v is not None and pd.notna(v) else float(orig.at[t, "current_price"])

    price = pd.Series({t: px(t) for t in all_t})
    company = pd.Series({t: orig.at[t, "company"] if t in orig.index else t for t in all_t})
    purchase = pd.Series({t: orig.at[t, "purchase_price"] if t in orig.index else px(t) for t in all_t})

    # ---- Compact table: one row per stock ----
    widths = [2.4, 1.3, 1.5, 1.5, 0.9]
    shares, removed = {}, {}
    with st.columns([3, 2])[0]:
        for col, name in zip(st.columns(widths), ["Stock", "Latest price", "Shares", "Value", "Remove"]):
            col.markdown(f"**{name}**")
        for t in all_t:
            r = st.columns(widths, vertical_alignment="center")
            seed = float(orig.at[t, "shares"]) if t in orig.index else float(added[t])
            r[0].markdown(f"**{t}** {'(new)' if t in added else company[t]}")
            r[1].markdown(f"${price[t]:,.2f}")
            shares[t] = r[2].number_input(f"Shares of {t}", min_value=0.0, value=seed, step=1.0, format="%g",
                                          key=f"sh_{t}", label_visibility="collapsed")
            removed[t] = r[4].checkbox(f"Remove {t}", key=f"rm_{t}", label_visibility="collapsed")
            r[3].markdown("removed" if removed[t] else f"${shares[t] * price[t]:,.2f}")

        active = [t for t in all_t if not removed[t] and shares[t] > 0]
        total_shares = sum(shares[t] for t in active)
        total = sum(shares[t] * price[t] for t in active)
        tr = st.columns(widths)
        tr[0].markdown("**TOTAL**")
        tr[2].markdown(f"**{total_shares:,.2f}**")
        tr[3].markdown(f"**${total:,.2f}**")

    o_price = pd.Series({t: px(t) for t in orig.index})
    o_value = orig["shares"] * o_price
    o_total = float(o_value.sum())
    o_w = o_value / o_total

    st.metric("Total portfolio value (latest prices)", f"${total:,.2f}",
              f"{usd(total - o_total)} vs original at latest prices (${o_total:,.0f})")
    st.caption(f"Latest prices are the last close on {prices_ff.index[-1]:%d %b %Y}.")

    n = len(active)
    if n == 0:
        st.error("No stocks left. Untick Remove on a stock or give one some shares.")
        st.stop()
    if n < 2:
        st.error("Keep at least 2 stocks with shares above zero. MPT needs more than one asset.")
        st.stop()
    if max_w * n < 1:
        st.error(f"With {n} stocks the max weight must be at least {1 / n:.0%}. "
                 "Raise 'Max weight per stock' in the sidebar or add more stocks.")
        st.stop()

    universe = list(orig.index) + [t for t in active if t not in orig.index]
    returns = prices_to_returns(prices, universe)
    if len(returns) < 60:
        st.error("Not enough overlapping price history for these stocks. Try removing the newest one.")
        st.stop()
    span = (returns.index[-1] - returns.index[0]).days / 365.25
    st.caption(f"Analysis window: {returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y} "
               f"({span:.1f} years), the same for the original and your portfolio.")
    if span < years - 0.5:
        st.warning(f"The window is shorter than the {years} years you chose because one of the stocks "
                   "has a shorter price history.")

    sh = pd.Series(shares)
    mod = holdings_from_shares(sh[active], price[active], company[active], purchase[active])
    weights = mod["weight"]
    mu_o, cov_o = annual_stats(returns[list(orig.index)])
    o_ret, o_vol, o_sh = portfolio_perf(o_w.values, mu_o, cov_o, rf)

    try:
        with st.spinner("Running optimisation..."):
            res = run_analysis(years=years, rf=rf, max_weight=max_w, returns=returns[active],
                               holdings=mod, label="Your portfolio")
    except Exception as e:
        st.error("The optimisation failed for this combination of stocks and settings.")
        st.exception(e)
        st.stop()

    y_ret, y_vol, y_sh = res["summary"].loc["Your portfolio"]

    tab_mpt, tab_var, tab_factor = st.tabs(["MPT analysis", "VaR: Marginal, Component, Incremental", "Factor-based construction"])

    with tab_mpt:
        st.subheader("Original vs your portfolio")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total value", usd(total), f"{usd(total - o_total)} vs original")
        m2.metric("Expected return", f"{y_ret:.1%}", f"{(y_ret - o_ret) * 100:+.1f} pp vs original")
        m3.metric("Volatility", f"{y_vol:.1%}", f"{(y_vol - o_vol) * 100:+.1f} pp vs original", delta_color="inverse")
        m4.metric("Sharpe ratio", f"{y_sh:.2f}", f"{y_sh - o_sh:+.2f} vs original")
        m5.metric("Stocks", f"{n}", f"{n - len(orig):+d} vs original")
        cmp = pd.DataFrame({"Return": [o_ret, y_ret], "Volatility": [o_vol, y_vol], "Sharpe": [o_sh, y_sh]},
                           index=["Original portfolio", "Your portfolio"])
        st.dataframe(cmp.style.format({"Return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}"}),
                     width="stretch")

        st.subheader("What changed")
        rows = []
        for t in all_t:
            in_o, in_n = t in orig.index, t in active
            if not in_o and not in_n:
                continue
            rows.append({
                "Ticker": t,
                "Status": "Added" if not in_o else ("Kept" if in_n else "Removed"),
                "Original shares": float(orig.at[t, "shares"]) if in_o else 0.0,
                "New shares": float(shares[t]) if in_n else 0.0,
                "Original value ($)": float(o_value[t]) if in_o else 0.0,
                "New value ($)": float(mod.at[t, "market_value"]) if in_n else 0.0,
                "Original weight": float(o_w[t]) if in_o else 0.0,
                "New weight": float(weights[t]) if in_n else 0.0,
            })
        chg = pd.DataFrame(rows).set_index("Ticker")
        chg["Weight change"] = chg["New weight"] - chg["Original weight"]
        st.dataframe(
            chg.style.format({"Original shares": "{:,.2f}", "New shares": "{:,.2f}", "Original value ($)": usd,
                              "New value ($)": usd, "Original weight": "{:.1%}", "New weight": "{:.1%}",
                              "Weight change": "{:+.1%}"}),
            width="stretch",
        )

        st.subheader("Optimised portfolios for your stocks")
        st.dataframe(res["summary"].style.format({"Return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}"}),
                     width="stretch")
        left, right = st.columns([3, 2])
        with left:
            st.pyplot(plot_results(res, extra={"Original portfolio": (o_vol, o_ret)}))
        with right:
            st.markdown(f"**Weights and suggested rebalance (value ${total:,.0f})**")
            fmt = {c: "{:.1%}" for c in res["weights"].columns if not c.startswith("Rebalance")}
            fmt["Rebalance to Max Sharpe ($)"] = usd
            st.dataframe(res["weights"].style.format(fmt), width="stretch")

        st.subheader("Correlation matrix")
        st.dataframe(res["corr"].style.background_gradient(cmap="RdYlGn_r", vmin=-1, vmax=1).format("{:.2f}"),
                     width="stretch")
        st.caption("Based on historical returns, which do not predict the future. Not financial advice.")

    with tab_var:
        st.caption("Parametric (variance-covariance) Value at Risk in dollars, for the same stocks, shares and "
                   "latest prices as above. Assumes normally distributed returns with zero mean.")
        v1, v2, _ = st.columns([1.2, 1.2, 4])
        conf = v1.selectbox("Confidence level", [0.90, 0.95, 0.99], index=1,
                            format_func=lambda c: f"{c:.0%}", key="var_conf")
        horizon = int(v2.number_input("Horizon (days)", min_value=1, max_value=30, value=1, step=1, key="var_h"))

        val_now = pd.Series({t: shares[t] * price[t] for t in active})
        vr = var_analysis(returns[active], val_now, conf, horizon)
        vr_o = var_analysis(returns[list(orig.index)], o_value, conf, horizon)
        delta = vr["portfolio_var"] - vr_o["portfolio_var"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(f"Portfolio VaR ({conf:.0%}, {horizon}d)", usd(vr["portfolio_var"]))
        k2.metric("VaR as % of value", f"{vr['portfolio_var'] / total:.2%}")
        k3.metric("Original portfolio VaR", usd(vr_o["portfolio_var"]))
        k4.metric("Incremental VaR of your changes", f"{'+' if delta >= 0 else '-'}${abs(delta):,.0f}",
                  f"{delta / vr_o['portfolio_var']:+.1%} vs original", delta_color="inverse")
        k5.metric("Diversification benefit", usd(vr["diversification_benefit"]))

        tbl = vr["table"].copy()
        tbl.insert(0, "Status", ["Added" if t not in orig.index else "Kept" for t in tbl.index])
        tbl.index.name = "Ticker"
        st.dataframe(
            tbl.style.format({"Value ($)": usd, "Weight": "{:.1%}", "Marginal VaR (per $1,000)": "${:,.2f}",
                              "Component VaR ($)": usd, "% of VaR": "{:.1%}", "Incremental VaR ($)": usd,
                              "Standalone VaR ($)": usd}),
            width="stretch",
        )
        st.caption(f"Component VaR adds up to the portfolio VaR ({usd(tbl['Component VaR ($)'].sum())}). "
                   "Stocks whose % of VaR is bigger than their weight add more risk than their size suggests.")
        st.pyplot(plot_var_contribution(vr["table"]))

        with st.expander("What do these three measures mean?"):
            st.markdown(
                "- **Marginal VaR**: how much the portfolio VaR rises if you put one more $1,000 into that stock "
                "(a rate of change).\n"
                "- **Component VaR**: that stock's share of today's portfolio VaR (marginal VaR x position size). "
                "The components add up exactly to the portfolio VaR.\n"
                "- **Incremental VaR**: the exact change in portfolio VaR from holding the whole position "
                "versus not holding it at all. It is close to Component VaR for small positions and differs for large ones.\n"
                "- **Standalone VaR**: the stock's VaR on its own. Their sum minus portfolio VaR is the diversification benefit.\n\n"
                "VaR is the loss you would not expect to exceed at the chosen confidence over the horizon. "
                "The normal-distribution assumption tends to understate the risk of extreme days."
            )


    with tab_factor:
        st.subheader("Factor exposures and factor-based construction")
        st.caption("Factor proxies are ETF-based spreads, not pure academic factor portfolios. "
                   "Exposures are OLS sensitivities estimated from daily returns.")

        # Independent lookback: factor regression history is not restricted by the MPT lookback.
        factor_years = st.slider(
            "Factor regression lookback (years)",
            min_value=1, max_value=10, value=5, step=1,
            help="This independently controls the stock and factor ETF history used for OLS exposures.",
            key="factor_lookback_years",
        )
        try:
            with st.spinner("Downloading stock and factor ETF history and estimating exposures..."):
                factor_asset_returns = fetch_asset_returns(active, factor_years)
                factor_returns = fetch_factor_returns(factor_years)
                common_factor_dates = factor_asset_returns.index.intersection(factor_returns.index)
                factor_asset_returns = factor_asset_returns.loc[common_factor_dates]
                factor_returns = factor_returns.loc[common_factor_dates]
                if len(common_factor_dates) == 0:
                    raise ValueError("No overlapping stock and factor ETF dates were found.")
                betas, factor_diagnostics = estimate_factor_exposures(
                    factor_asset_returns, factor_returns
                )
        except Exception as e:
            st.error("Factor data or exposure estimation failed.")
            st.exception(e)
            st.stop()

        st.caption(
            f"Regression sample: {factor_asset_returns.index.min():%d %b %Y} to "
            f"{factor_asset_returns.index.max():%d %b %Y} | "
            f"{len(factor_asset_returns):,} daily observations | "
            f"Requested lookback: {factor_years} year(s)."
        )

        current_factor_weights = pd.Series(weights, index=weights.index)
        current_exposure = portfolio_factor_exposure(current_factor_weights, betas)
        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown("**Stock-level factor exposures (regression betas)**")
            st.dataframe(betas.style.format("{:.2f}"), width="stretch")
        with fc2:
            st.markdown("**Current portfolio factor exposures**")
            st.dataframe(current_exposure.rename("Current exposure").to_frame().style.format("{:.2f}"),
                         width="stretch")
        st.markdown("**Regression diagnostics**")
        st.dataframe(
            factor_diagnostics[[
                "Alpha (daily)", "Alpha (annualised, approx.)",
                "Alpha p-value", "R-squared", "Adjusted R-squared",
                "Observations", "HAC max lags",
            ]].style.format({
                "Alpha (daily)": "{:.4%}",
                "Alpha (annualised, approx.)": "{:.2%}",
                "Alpha p-value": "{:.4g}",
                "R-squared": "{:.3f}",
                "Adjusted R-squared": "{:.3f}",
            }),
            width="stretch",
        )

        st.markdown("**Factor statistical significance — HAC/Newey-West**")
        significance_rows = []
        for ticker in betas.index:
            for factor in betas.columns:
                p_value = float(factor_diagnostics.loc[ticker, f"{factor} p-value"])
                significance_rows.append({
                    "Stock": ticker,
                    "Factor": factor,
                    "Beta": float(betas.loc[ticker, factor]),
                    "Robust SE": float(factor_diagnostics.loc[ticker, f"{factor} HAC SE"]),
                    "t-stat": float(factor_diagnostics.loc[ticker, f"{factor} t-stat"]),
                    "p-value": p_value,
                    "95% CI lower": float(factor_diagnostics.loc[ticker, f"{factor} 95% CI lower"]),
                    "95% CI upper": float(factor_diagnostics.loc[ticker, f"{factor} 95% CI upper"]),
                    "Significant at 5%": p_value < 0.05,
                })
        significance_df = pd.DataFrame(significance_rows)
        st.dataframe(
            significance_df.style.format({
                "Beta": "{:.3f}", "Robust SE": "{:.3f}",
                "t-stat": "{:.2f}", "p-value": "{:.4g}",
                "95% CI lower": "{:.3f}", "95% CI upper": "{:.3f}",
            }),
            width="stretch",
        )
        st.caption(
            "Each p-value tests whether that factor beta differs from zero. "
            "HAC/Newey-West standard errors account for heteroskedasticity and "
            "autocorrelation. p < 0.05 is marked statistically significant; "
            "this is evidence about the historical regression, not a guarantee "
            "of future factor exposure."
        )

        st.divider()
        st.markdown("**Construct a factor-aware portfolio**")
        mode_label = st.radio("Construction approach", ["Factor neutral", "Smart beta"], horizontal=True,
                              key="factor_mode")
        factor_mode = "neutral" if mode_label == "Factor neutral" else "smart_beta"
        objective = st.selectbox("Optimisation objective", ["Minimum volatility", "Maximum Sharpe"],
                                 key="factor_objective")
        factor_tolerance = st.slider("Exposure tolerance", 0.05, 0.50, 0.15, 0.05,
                                     help="Allowed deviation around each target exposure.", key="factor_tol")
        target_exposures = {}
        if factor_mode == "smart_beta":
            st.caption("Set desired style-factor tilts. Market exposure is targeted around 1.0.")
            defaults = {"Size": 0.15, "Value": 0.15, "Momentum": 0.20,
                        "Quality": 0.20, "Low Volatility": 0.15}
            cols = st.columns(5)
            for col, factor in zip(cols, STYLE_FACTORS):
                target_exposures[factor] = col.number_input(factor, min_value=-1.0, max_value=1.0,
                                                            value=defaults[factor], step=0.05,
                                                            key=f"smart_target_{factor}")
        if st.button("Optimise factor portfolio", type="primary", key="run_factor_opt"):
            try:
                factor_weights, target_factor_exposure, factor_stats = construct_factor_portfolio(
                    returns[active], factor_returns, betas, mode=factor_mode, max_weight=max_w,
                    risk_free_rate=rf, target_exposures=target_exposures,
                    tolerance=factor_tolerance, objective=objective)
                st.session_state["factor_result"] = {
                    "weights": factor_weights, "exposures": target_factor_exposure,
                    "stats": factor_stats, "betas": betas, "factor_returns": factor_returns}
            except Exception as e:
                st.error(str(e))

        factor_result = st.session_state.get("factor_result")
        if factor_result:
            fw = factor_result["weights"]
            fe = factor_result["exposures"]
            fs = factor_result["stats"]
            st.markdown("**Factor-optimised portfolio metrics**")
            q1, q2, q3 = st.columns(3)
            q1.metric("Expected annual return", f"{fs['Expected return']:.2%}")
            q2.metric("Annual volatility", f"{fs['Volatility']:.2%}")
            q3.metric("Sharpe ratio", f"{fs['Sharpe']:.2f}")
            st.markdown("**Recommended factor portfolio weights**")
            factor_weight_table = pd.DataFrame({"Current weight": current_factor_weights,
                                                "Factor portfolio weight": fw,
                                                "Change": fw - current_factor_weights}).fillna(0)
            st.dataframe(factor_weight_table.style.format("{:.2%}"), width="stretch")
            st.markdown("**Current vs constructed factor exposures**")
            exposure_compare = pd.DataFrame({"Current": current_exposure, "Factor portfolio": fe})
            st.dataframe(exposure_compare.style.format("{:.2f}"), width="stretch")
            attribution = factor_attribution(fw, betas, factor_result["factor_returns"])
            st.markdown("**Estimated factor-return attribution**")
            st.dataframe(attribution.style.format({"Exposure": "{:.2f}",
                                                   "Annual factor return": "{:.2%}",
                                                   "Estimated contribution": "{:.2%}"}),
                         width="stretch")
            st.caption("Factor attribution is an approximate historical decomposition, not a forecast. "
                       "ETF proxy spreads can contain unintended exposures and estimation error.")


def _in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if _in_streamlit():
    run_streamlit()
elif __name__ == "__main__":
    main()
