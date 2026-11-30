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

    rc = {
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
        "axes.titlecolor": TEXT, "font.size": 11,
    }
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

    # ---- Build your portfolio: add / remove stocks and set shares ----
    st.subheader("Build your portfolio")
    st.caption("Add or remove stocks and set how many shares of each you hold. Each position is valued at the "
               "latest price (shares x price) and the total is added up for you.")
    remove = st.multiselect("Remove stocks", list(orig.index), key="remove")
    raw = st.text_input("Add stocks: TICKER or TICKER:SHARES, separated by commas",
                        placeholder="e.g. NVDA:25, MSFT:10  (shares default to 10 if left out)", key="add_raw")

    new_qty, invalid, dup = {}, [], []
    for seg in [x.strip() for x in re.split(r"[,;]+", raw.upper()) if x.strip()]:
        m = re.fullmatch(r"([A-Z0-9.\-]{1,10})(?:[:\s]+(\d+(?:\.\d+)?))?", seg)
        if not m:
            invalid.append(seg)
            continue
        t, qty = m.group(1), float(m.group(2)) if m.group(2) else 10.0
        if qty <= 0:
            invalid.append(seg)
        elif t in orig.index:
            dup.append(t)
        elif t not in new_qty:
            new_qty[t] = qty
    new = list(new_qty)
    if invalid:
        st.warning(f"Ignored: {', '.join(invalid)}. Use TICKER or TICKER:SHARES, separated by commas.")
    if dup:
        st.info(f"Already in your portfolio: {', '.join(dup)}. Change their shares in the table below.")

    @st.cache_data(show_spinner=False, ttl=3600)
    def get_prices(tickers: tuple, yrs: int) -> pd.DataFrame:
        return fetch_prices(list(tickers), yrs)

    try:
        with st.spinner("Downloading price history from Yahoo Finance (can take up to a minute)..."):
            prices = get_prices(tuple(list(orig.index) + new), years)
    except Exception as e:
        st.error("Price download failed, so the latest prices and MPT results can't be calculated.")
        st.exception(e)
        st.info("Yahoo Finance sometimes rate-limits cloud servers. Wait a minute and use "
                "**Rerun** from the menu (top right).")
        st.stop()

    bad = [t for t in new if t not in prices.columns]
    if bad:
        st.warning(f"No price data found for: {', '.join(bad)}. They were skipped.")
    new = [t for t in new if t in prices.columns]
    gone = [t for t in orig.index if t not in prices.columns]
    if gone:
        st.error(f"No price data came back for your holdings: {', '.join(gone)}. Try Rerun.")
        st.stop()

    kept = [t for t in orig.index if t not in remove]
    tickers = kept + new
    if not tickers:
        st.error("Your portfolio is empty. Un-remove a stock or add one.")
        st.stop()

    universe = list(orig.index) + new
    returns = prices_to_returns(prices, universe)
    if len(returns) < 60:
        st.error("Not enough overlapping price history for these stocks. Try removing the newest one.")
        st.stop()
    span = (returns.index[-1] - returns.index[0]).days / 365.25
    last_date = prices.ffill().index[-1]
    latest = prices.ffill().iloc[-1]
    st.caption(f"Latest prices are the last close on {last_date:%d %b %Y}. Analysis window: "
               f"{returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y} ({span:.1f} years), "
               "the same for the original and your portfolio.")
    if span < years - 0.5:
        st.warning(f"The window is shorter than the {years} years you chose because one of the stocks "
                   "has a shorter price history.")

    def px(t):
        v = latest.get(t)
        return float(v) if v is not None and pd.notna(v) else float(orig.at[t, "current_price"])

    price = pd.Series({t: px(t) for t in tickers})
    company = pd.Series({t: orig.at[t, "company"] if t in orig.index else t for t in tickers})
    purchase = pd.Series({t: orig.at[t, "purchase_price"] if t in orig.index else px(t) for t in tickers})
    seed = pd.Series({t: float(orig.at[t, "shares"]) if t in orig.index else new_qty[t] for t in tickers})

    editor_df = pd.DataFrame({"Company": company, "Latest price ($)": price, "Shares": seed}, index=tickers)
    editor_df.index.name = "Ticker"
    st.markdown("**Shares held** (edit the Shares column)")
    edited = st.data_editor(
        editor_df, key="shares|" + ",".join(f"{t}:{seed[t]:g}" for t in tickers),
        disabled=["Company", "Latest price ($)"],
        column_config={"Latest price ($)": st.column_config.NumberColumn(format="$%.2f"),
                       "Shares": st.column_config.NumberColumn(min_value=0.0, step=1.0, format="%.2f")},
        width="stretch",
    )
    shares = pd.to_numeric(edited["Shares"], errors="coerce").fillna(0).clip(lower=0)
    active = [t for t in tickers if shares[t] > 0]
    if not active:
        st.error("All share counts are zero. Give at least one stock some shares.")
        st.stop()

    # ---- Add-up at latest prices ----
    value = shares * price
    total = float(value.sum())
    o_price = pd.Series({t: px(t) for t in orig.index})
    o_value = orig["shares"] * o_price
    o_total = float(o_value.sum())
    o_w = o_value / o_total

    pos = pd.DataFrame({"Shares": shares, "Latest price ($)": price, "Value ($)": value})
    pos.loc["TOTAL"] = [shares.sum(), np.nan, total]
    st.dataframe(pos.style.format({"Shares": "{:,.2f}", "Latest price ($)": "${:,.2f}", "Value ($)": "${:,.2f}"},
                                  na_rep=""), width="stretch")
    st.metric("Total portfolio value (latest prices)", f"${total:,.2f}",
              f"{usd(total - o_total)} vs original at latest prices (${o_total:,.0f})")

    n = len(active)
    if n < 2:
        st.error("Keep at least 2 stocks with shares above zero. MPT needs more than one asset.")
        st.stop()
    if max_w * n < 1:
        st.error(f"With {n} stocks the max weight must be at least {1 / n:.0%}. "
                 "Raise 'Max weight per stock' in the sidebar or add more stocks.")
        st.stop()

    mod = holdings_from_shares(shares[active], price[active], company[active], purchase[active])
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

    # ---- Results ----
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
    for t in list(orig.index) + new:
        in_o, in_n = t in orig.index, t in active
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
