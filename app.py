"""
Modern Portfolio Theory (MPT) analysis.

The Streamlit page starts with a BLANK portfolio. The user searches the full list of
US-listed stocks (NASDAQ, NYSE, NYSE American) and adds them with a share count.
Every position is valued at a LIVE price (Yahoo Finance quotes, auto-refreshing), and all
calculations (value, weights, MPT metrics, rebalance amounts, VaR) recalculate from them.

The stock list comes from the official Nasdaq Trader symbol directory (refreshed daily) and
is cached to data/us_tickers.csv so the app still works if the site is briefly unreachable.

The command-line version (python app.py) still reads holdings from data/portfolio.csv.

Usage:
    streamlit run app.py        # blank portfolio, full US universe, live prices (Streamlit >= 1.50)
    python app.py               # CLI using data/portfolio.csv
    python app.py --years 5 --rf 0.04 --max-weight 0.30 --min-weight 0.05 --save
"""
from __future__ import annotations

import argparse
import html
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

TRADING_DAYS = 252
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "portfolio.csv"
DEFAULT_MIN_WEIGHT = 0.05   # every stock in the optimised portfolios gets at least this share

# --- US stock universe (official Nasdaq Trader symbol directory) ---
NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
UNIVERSE_CACHE = Path(__file__).parent / "data" / "us_tickers.csv"
EXCHANGE_NAMES = {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX", "V": "IEX"}
_NOT_COMMON = re.compile(r"\b(warrants?|rights?|units?|preferred|notes?|debentures?|depositary)\b", re.I)

# Short fallback list, only used if the symbol directory can't be downloaded and nothing is cached
FALLBACK_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "JNJ",
                    "WMT", "XOM", "KO", "DIS", "NFLX", "AMD", "BRK-B", "PG", "UNH", "HD"]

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

# Page styling: narrower content width, tidy metric cards, aligned table cells
APP_CSS = """
<style>
.block-container {max-width: 1280px; padding-top: 2.2rem; padding-bottom: 3rem;}
h1 {font-size: 2rem !important; margin-bottom: 0.2rem;}
h2, h3 {margin-top: 0.4rem !important;}
div[data-testid="stMetric"] {
    background: rgba(128,128,128,0.07); border: 1px solid rgba(128,128,128,0.22);
    border-radius: 10px; padding: 10px 14px;
}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
div[data-testid="stNumberInput"] input {text-align: right;}
.cell {display: flex; align-items: center; min-height: 40px; font-size: 0.95rem;
       white-space: nowrap; overflow: hidden;}
.cell.right {justify-content: flex-end; text-align: right;}
.cell.head {font-weight: 600; font-size: 0.75rem; text-transform: uppercase;
            letter-spacing: 0.05em; opacity: 0.65; min-height: 28px;}
.cell .sub {opacity: 0.55; font-size: 0.8rem; margin-left: 8px; overflow: hidden;
            text-overflow: ellipsis; min-width: 0;}
.pill {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.8rem;
       background: rgba(128,128,128,0.12); border: 1px solid rgba(128,128,128,0.25);}
</style>
"""


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _read_symdir(url: str) -> pd.DataFrame:
    """Download one pipe-delimited Nasdaq Trader symbol file."""
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        text = r.read().decode("utf-8", "ignore")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("File Creation Time")]
    return pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str)


def load_us_universe() -> tuple[pd.DataFrame, str]:
    """All US-listed securities with columns ticker, name, exchange, etf.

    Tries the live Nasdaq Trader directory, then the local cache, then a short built-in list.
    Returns (dataframe, source_description).
    """
    try:
        nq, ot = _read_symdir(NASDAQ_URL), _read_symdir(OTHER_URL)
        a = pd.DataFrame({"ticker": nq["Symbol"], "name": nq["Security Name"], "exchange": "NASDAQ",
                          "etf": nq["ETF"], "test": nq["Test Issue"]})
        b = pd.DataFrame({"ticker": ot["ACT Symbol"], "name": ot["Security Name"],
                          "exchange": ot["Exchange"].map(EXCHANGE_NAMES).fillna("Other"),
                          "etf": ot["ETF"], "test": ot["Test Issue"]})
        df = pd.concat([a, b], ignore_index=True)
        df = df.dropna(subset=["ticker"])
        df["ticker"] = df["ticker"].str.strip().str.upper()
        df = df[(df["test"] != "Y") & ~df["ticker"].str.contains(r"[$^]", regex=True)]
        df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)   # Yahoo style: BRK.B -> BRK-B
        df["name"] = df["name"].fillna("").str.split(" - ").str[0].str.strip()
        df = df[~df["name"].str.contains(_NOT_COMMON)]
        df = df.drop_duplicates("ticker")[["ticker", "name", "exchange", "etf"]].reset_index(drop=True)
        try:
            UNIVERSE_CACHE.parent.mkdir(exist_ok=True)
            df.to_csv(UNIVERSE_CACHE, index=False)
        except Exception:
            pass
        return df, "Nasdaq Trader (live download)"
    except Exception:
        if UNIVERSE_CACHE.exists():
            try:
                return pd.read_csv(UNIVERSE_CACHE, dtype=str).fillna(""), "local cache (data/us_tickers.csv)"
            except Exception:
                pass
        df = pd.DataFrame({"ticker": FALLBACK_TICKERS, "name": FALLBACK_TICKERS,
                           "exchange": "NASDAQ/NYSE", "etf": "N"})
        return df, "short built-in list (could not reach nasdaqtrader.com)"


def load_portfolio(path: str | Path = DEFAULT_PORTFOLIO) -> pd.DataFrame:
    """Load holdings from CSV (CLI only) and compute market value, weight and gain."""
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


def _bounds(n: int, min_weight: float, max_weight: float) -> list[tuple[float, float]]:
    """Per-stock (min, max) weight bounds, with clear errors when they can't be met."""
    if not 0 <= min_weight <= max_weight <= 1:
        raise ValueError("Need 0 <= min weight <= max weight <= 1.")
    if min_weight * n > 1 + 1e-9:
        raise ValueError(f"A {min_weight:.0%} minimum weight is impossible with {n} stocks "
                         f"(the most it can be is {1 / n:.1%}).")
    if max_weight * n < 1 - 1e-9:
        raise ValueError(f"A {max_weight:.0%} maximum weight is impossible with {n} stocks "
                         f"(it must be at least {1 / n:.1%}).")
    return [(min_weight, max_weight)] * n


def _optimise(objective, n, bounds, constraints, w0=None):
    # Equal weights satisfy any feasible (min, max) bounds, so they are a safe default start.
    w0 = np.repeat(1 / n, n) if w0 is None else w0
    res = minimize(
        objective, w0, method="SLSQP", bounds=bounds, constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(f"Optimisation failed: {res.message}")
    return res.x


def min_variance(mu, cov, max_weight=1.0, min_weight=0.0):
    n = len(mu)
    return _optimise(
        lambda w: w @ cov.values @ w, n, _bounds(n, min_weight, max_weight),
        [{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )


def max_sharpe(mu, cov, rf, max_weight=1.0, min_weight=0.0):
    n = len(mu)
    return _optimise(
        lambda w: -portfolio_perf(w, mu, cov, rf)[2], n, _bounds(n, min_weight, max_weight),
        [{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )


def efficient_frontier(mu, cov, max_weight=1.0, min_weight=0.0, points=40) -> pd.DataFrame:
    n = len(mu)
    bounds = _bounds(n, min_weight, max_weight)
    w_min = min_variance(mu, cov, max_weight, min_weight)
    lo = float(w_min @ mu.values)

    # Highest return reachable under the bounds (an LP). This replaces the old "0.9" heuristic,
    # which is not valid once every stock must hold at least min_weight.
    top = linprog(-mu.values, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=bounds, method="highs")
    hi = lo + (float(-top.fun) - lo) * 0.995 if top.success else float(mu.max())

    rows = []
    for target in np.linspace(lo, hi, points):
        cons = [
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w, t=target: w @ mu.values - t},
        ]
        try:
            w = _optimise(lambda w: w @ cov.values @ w, n, bounds, cons, w_min)
        except RuntimeError:
            continue
        rows.append({"return": target, "volatility": float(np.sqrt(w @ cov.values @ w))})
    return pd.DataFrame(rows)


def random_portfolios(mu, cov, rf, n_sims=10_000, seed=42, min_weight=0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Every random portfolio holds at least min_weight of each stock, so the cloud
    # matches the constrained frontier.
    w = min_weight + (1 - len(mu) * min_weight) * rng.dirichlet(np.ones(len(mu)), n_sims)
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
    holdings=None, label="Current", min_weight=0.0,
) -> dict:
    if holdings is None:
        holdings = load_portfolio(portfolio_path)
    tickers = holdings.index.tolist()
    if returns is None:
        returns = fetch_returns(tickers, years)
    mu, cov = annual_stats(returns[tickers])

    w_cur = holdings["weight"].reindex(tickers).values
    w_min = min_variance(mu, cov, max_weight, min_weight)
    w_sharpe = max_sharpe(mu, cov, rf, max_weight, min_weight)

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
        "frontier": efficient_frontier(mu, cov, max_weight, min_weight, points=20),
        "random": random_portfolios(mu, cov, rf, min_weight=min_weight),
        "rf": rf,
        "label": label,
        "min_weight": min_weight,
        "max_weight": max_weight,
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
        fig, ax = plt.subplots(figsize=(10, 6.2))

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
        fig, ax = plt.subplots(figsize=(9, 4.8))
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
    p.add_argument("--min-weight", type=float, default=DEFAULT_MIN_WEIGHT,
                   help="floor per stock, e.g. 0.05 (use 0 to allow stocks to drop out)")
    p.add_argument("--save", action="store_true", help="save chart + CSVs to outputs/")
    a = p.parse_args()

    res = run_analysis(a.portfolio, a.years, a.rf, a.max_weight, min_weight=a.min_weight)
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
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime

    import streamlit as st
    from factor_based import (fetch_asset_returns, load_fama_french_data, prepare_excess_returns,
                              estimate_factor_exposures, portfolio_factor_exposure, factor_attribution,
                              construct_factor_portfolio, STYLE_FACTORS, FF5_COLUMNS)

    st.set_page_config(page_title="Portfolio MPT Analysis", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.title("Portfolio Analysis: Modern Portfolio Theory")
    st.caption("Build a portfolio from US-listed stocks using a manually refreshed, static price snapshot.")

    # ---- Manual price snapshot helpers ----
    def get_live_prices(tickers: tuple) -> dict:
        """Fetch quotes only when explicitly requested or when a ticker is first added."""
        import yfinance as yf

        def one(t):
            try:
                p = yf.Ticker(t).fast_info["last_price"]
                return t, float(p) if p is not None and np.isfinite(p) else None
            except Exception:
                return t, None

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(tickers)))) as ex:
            return dict(ex.map(one, tickers))

    @st.cache_data(show_spinner="Loading the US stock list (NASDAQ + NYSE)...", ttl=86400)
    def get_universe():
        return load_us_universe()

    # ---- Small layout helpers ----
    def cell(target, text, align="left", head=False, bold=False):
        """One aligned table cell (HTML so numbers can be right-aligned)."""
        cls = f"cell {align}" + (" head" if head else "")
        style = " style='font-weight:600'" if bold else ""
        target.markdown(f"<div class='{cls}'{style}>{text}</div>", unsafe_allow_html=True)

    money = lambda v: f"&#36;{v:,.2f}"          # &#36; = "$" (avoids Markdown math parsing)
    usd = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"

    # ---- Sidebar ----
    st.sidebar.header("Settings")
    years = st.sidebar.slider("Years of history", 1, 10, 5)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.04, 0.005, format="%.3f")
    max_w = st.sidebar.slider("Max weight per stock", 0.10, 1.00, 0.30, 0.05)
    min_pct = st.sidebar.slider("Min weight per stock (%)", 0, 20, int(DEFAULT_MIN_WEIGHT * 100), 1,
                                help="Every stock in the optimised portfolios gets at least this share. "
                                     "Set to 0 to let the optimiser drop stocks entirely.")
    min_w = min_pct / 100
    st.sidebar.divider()
    st.sidebar.caption("Stock prices stay fixed until you request an update.")
    refresh_prices = st.sidebar.button("Refresh stock prices", type="primary")

    # ---- Stock universe ----
    uni_all, uni_src = get_universe()
    names = uni_all.set_index("ticker")["name"].to_dict()
    st.session_state.setdefault("added", {})

    def add_picked():
        qty = float(st.session_state.get("new_qty", 10.0))
        for t in st.session_state.get("pick_tickers", []):
            st.session_state["added"].setdefault(t, qty)
        st.session_state["pick_tickers"] = []

    def add_custom():
        t = st.session_state.get("new_ticker", "").strip().upper().replace(".", "-")
        qty = float(st.session_state.get("new_qty", 10.0))
        if not re.fullmatch(r"[A-Z0-9\-]{1,10}", t):
            st.session_state["add_msg"] = ("warning", "Enter a valid ticker, for example NVDA.")
        elif t in st.session_state["added"]:
            st.session_state["add_msg"] = ("info", f"{t} is already in your portfolio. Change its shares in the table.")
        else:
            st.session_state["added"][t] = qty
            st.session_state["new_ticker"] = ""

    def remove_stock(t):
        st.session_state["added"].pop(t, None)
        st.session_state.pop(f"sh_{t}", None)

    def clear_added():
        for t in list(st.session_state["added"]):
            st.session_state.pop(f"sh_{t}", None)
        st.session_state["added"] = {}

    # ---- Add stocks card ----
    with st.container(border=True):
        st.markdown("**Add stocks**")
        s_col, q_col, a_col, f_col = st.columns([5, 1.2, 1.3, 1.1], vertical_alignment="bottom")

        with f_col:
            with st.popover("Filters", width="stretch"):
                ex_options = sorted(uni_all["exchange"].unique())
                ex_default = [e for e in ["NASDAQ", "NYSE"] if e in ex_options] or ex_options
                exch = st.multiselect("Exchanges", ex_options, default=ex_default, key="exch_filter")
                incl_etf = st.checkbox("Include ETFs", value=False, key="incl_etf")

        uni = uni_all[uni_all["exchange"].isin(exch)]
        if not incl_etf:
            uni = uni[uni["etf"] != "Y"]
        uni = uni.sort_values("ticker")
        options = uni["ticker"].tolist()
        labels = {t: f"{t}: {n} ({e})" for t, n, e in zip(uni["ticker"], uni["name"], uni["exchange"])}

        s_col.multiselect("Search by ticker or company", options, key="pick_tickers",
                          format_func=lambda t: labels.get(t, t),
                          placeholder="e.g. NVDA or Apple")
        q_col.number_input("Shares each", min_value=1.0, value=10.0, step=1.0, format="%g", key="new_qty")
        a_col.button("Add selected", on_click=add_picked, key="add_pick_btn", type="primary", width="stretch")
        st.caption(f"{len(options):,} US-listed stocks · source: {uni_src}")

        with st.expander("Add a ticker that isn't in the list"):
            x1, x2, _ = st.columns([2, 1, 4], vertical_alignment="bottom")
            x1.text_input("Ticker", key="new_ticker", placeholder="e.g. BRK-B", max_chars=10)
            x2.button("Add ticker", on_click=add_custom, key="add_btn", width="stretch")

    msg = st.session_state.pop("add_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])

    if not st.session_state["added"]:
        st.info("Your portfolio is empty. Add at least 2 stocks above to see portfolio values and the MPT analysis.")
        st.stop()

    @st.cache_data(show_spinner=False, ttl=3600)
    def get_prices(tickers: tuple, yrs: int) -> pd.DataFrame:
        return fetch_prices(list(tickers), yrs)

    try:
        with st.spinner("Downloading price history from Yahoo Finance (can take up to a minute)..."):
            prices = get_prices(tuple(st.session_state["added"]), years)
    except Exception as e:
        st.error("Price download failed, so the latest prices and MPT results can't be calculated.")
        st.exception(e)
        st.info("Yahoo Finance sometimes rate-limits cloud servers. Wait a minute and use "
                "**Rerun** from the menu (top right).")
        st.stop()

    bad = [t for t in st.session_state["added"] if t not in prices.columns]
    for t in bad:
        st.session_state["added"].pop(t, None)
        st.session_state.pop(f"sh_{t}", None)
    if bad:
        st.warning(f"No price data found for: {', '.join(bad)}. They were not added.")
    if not st.session_state["added"]:
        st.info("No valid stocks left. Add a valid ticker above.")
        st.stop()

    added = dict(st.session_state["added"])
    all_t = list(added)
    prices_ff = prices.ffill()
    latest = prices_ff.iloc[-1]

    # ---- Static price snapshot ----
    # Quotes are fetched once per ticker and kept in session state. They are not
    # refreshed by ordinary Streamlit reruns (e.g. changing shares or settings).
    st.session_state.setdefault("price_snapshot", {})
    st.session_state.setdefault("price_snapshot_time", None)
    snapshot = st.session_state["price_snapshot"]

    # Remove snapshots for stocks that are no longer in the portfolio.
    for ticker in list(snapshot):
        if ticker not in all_t:
            snapshot.pop(ticker, None)

    # A manual refresh clears the snapshot; missing quotes are fetched below.
    if refresh_prices:
        snapshot.clear()
        st.session_state["price_snapshot_time"] = None

    missing = [ticker for ticker in all_t if ticker not in snapshot]
    if missing:
        with st.spinner("Fetching prices for newly added stocks..."):
            fetched = get_live_prices(tuple(missing))
        # Store None too, so a failed quote does not trigger a network retry on
        # every rerun. The historical closing price is used as its fallback.
        snapshot.update({ticker: fetched.get(ticker) for ticker in missing})
        if any(value is not None for value in fetched.values()):
            st.session_state["price_snapshot_time"] = datetime.now()

    live = {ticker: value for ticker, value in snapshot.items() if value is not None}

    def px(t):
        value = snapshot.get(t)
        if value is None:
            value = latest.get(t)
        return float(value)

    price = pd.Series({t: px(t) for t in all_t})
    company = pd.Series({t: names.get(t) or t for t in all_t})
    purchase = price.copy()  # no cost basis for a blank portfolio

    # ---- Holdings card: aligned table (left) + key figures (right) ----
    widths = [3.0, 1.2, 1.3, 1.5, 1.0, 0.6]
    shares, weight_slots = {}, {}
    tbl_col, kpi_col = st.columns([3.2, 1.2])

    with tbl_col:
        with st.container(border=True):
            h1, h2 = st.columns([4, 1], vertical_alignment="center")
            h1.markdown("**Your holdings**")
            h2.button("Clear all", on_click=clear_added, key="clear_btn", width="stretch")

            head = st.columns(widths, vertical_alignment="center")
            for col, (name, al) in zip(head, [("Stock", "left"), ("Price snapshot", "right"), ("Shares", "right"),
                                              ("Value", "right"), ("Weight", "right"), ("", "left")]):
                cell(col, name, al, head=True)

            for t in all_t:
                r = st.columns(widths, vertical_alignment="center")
                nm = company[t] if company[t] != t else ""
                cell(r[0], f"<span style='font-weight:600'>{html.escape(t)}</span>"
                           f"<span class='sub'>{html.escape(nm)}</span>")
                cell(r[1], money(price[t]), "right")
                shares[t] = r[2].number_input(f"Shares of {t}", min_value=0.0, value=float(added[t]), step=1.0,
                                              format="%g", key=f"sh_{t}", label_visibility="collapsed")
                cell(r[3], money(shares[t] * price[t]), "right")
                weight_slots[t] = r[4].empty()
                r[5].button("✕", key=f"rm_{t}", on_click=remove_stock, args=(t,), help=f"Remove {t}",
                            type="tertiary")

            active = [t for t in all_t if shares[t] > 0]
            total_shares = sum(shares[t] for t in active)
            total = sum(shares[t] * price[t] for t in active)

            for t in all_t:
                w = (shares[t] * price[t] / total) if total > 0 else 0.0
                cell(weight_slots[t], f"{w:.1%}", "right")

            st.divider()
            tr = st.columns(widths, vertical_alignment="center")
            cell(tr[0], "Total", bold=True)
            cell(tr[2], f"{total_shares:,.2f}", "right", bold=True)
            cell(tr[3], money(total), "right", bold=True)
            cell(tr[4], "100.0%" if total > 0 else "–", "right", bold=True)

    with kpi_col:
        st.metric("Total value", f"${total:,.2f}")
        st.metric("Stocks in portfolio", f"{len(active)}")
        snapshot_time = st.session_state.get("price_snapshot_time")
        if snapshot_time:
            st.markdown(
                f"<span class='pill'>Price snapshot · {snapshot_time:%d %b %Y %H:%M:%S}</span>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"{len(live)}/{len(all_t)} tickers have a fetched quote. "
                "Prices remain fixed until you click Refresh stock prices; missing quotes use the last close."
            )
        else:
            st.markdown("<span class='pill'>Historical closing prices</span>", unsafe_allow_html=True)
            st.caption(f"Prices are the last close on {prices_ff.index[-1]:%d %b %Y}. Click Refresh stock prices to request quotes.")

    n = len(active)
    if n < 2:
        st.error("Keep at least 2 stocks with shares above zero. MPT needs more than one asset.")
        st.stop()
    if max_w * n < 1:
        st.error(f"With {n} stocks the max weight must be at least {1 / n:.0%}. "
                 "Raise 'Max weight per stock' in the sidebar or add more stocks.")
        st.stop()
    if min_w > max_w:
        st.error("Minimum weight can't be larger than maximum weight. "
                 "Lower 'Min weight per stock' or raise 'Max weight per stock' in the sidebar.")
        st.stop()
    if min_w * n > 1:
        st.error(f"With {n} stocks the minimum weight can be at most {1 / n:.0%}. "
                 "Lower 'Min weight per stock' in the sidebar or remove a stock.")
        st.stop()

    returns = prices_to_returns(prices, active)
    if len(returns) < 60:
        st.error("Not enough overlapping price history for these stocks. Try removing the newest one.")
        st.stop()
    span = (returns.index[-1] - returns.index[0]).days / 365.25
    st.caption(f"Analysis window: {returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y} "
               f"({span:.1f} years).")
    if span < years - 0.5:
        st.warning(f"The window is shorter than the {years} years you chose because one of the stocks "
                   "has a shorter price history.")

    sh = pd.Series(shares)
    mod = holdings_from_shares(sh[active], price[active], company[active], purchase[active])
    weights = mod["weight"]

    try:
        with st.spinner("Running optimisation..."):
            res = run_analysis(years=years, rf=rf, max_weight=max_w, min_weight=min_w,
                               returns=returns[active], holdings=mod, label="Your portfolio")
    except Exception as e:
        st.error("The optimisation failed for this combination of stocks and settings.")
        st.exception(e)
        st.stop()

    y_ret, y_vol, y_sh = res["summary"].loc["Your portfolio"]

    tab_mpt, tab_var, tab_stress, tab_factor, tab_egarch = st.tabs(
        ["MPT analysis", "VaR", "Stress testing", "Factor-based construction", "EGARCH volatility"])

    # ------------------------------------------------------------------ MPT
    with tab_mpt:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Expected return", f"{y_ret:.1%}")
        m2.metric("Volatility", f"{y_vol:.1%}")
        m3.metric("Sharpe ratio", f"{y_sh:.2f}")
        m4.metric("Stocks", f"{n}")

        st.caption(f"Optimised portfolios hold between {min_w:.0%} and {max_w:.0%} in each stock.")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Efficient frontier")
            st.pyplot(plot_results(res))
        with right:
            st.subheader("Your portfolio vs optimised")
            st.dataframe(res["summary"].style.format({"Return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}"}),
                         width="content")
            st.subheader("Weights and rebalance")
            st.caption(f"Portfolio value {usd(total)}")
            fmt = {c: "{:.1%}" for c in res["weights"].columns if not c.startswith("Rebalance")}
            fmt["Rebalance to Max Sharpe ($)"] = usd
            st.dataframe(res["weights"].style.format(fmt), width="content")

        st.subheader("Correlation matrix")
        st.dataframe(res["corr"].style.background_gradient(cmap="RdYlGn_r", vmin=-1, vmax=1).format("{:.2f}"),
                     width="content")
        st.caption("Based on historical returns, which do not predict the future. Not financial advice.")

    # ------------------------------------------------------------------ VaR
    with tab_var:
        st.caption("Parametric (variance-covariance) Value at Risk in dollars, for your stocks, shares and "
                   "live prices. Assumes normally distributed returns with zero mean.")
        v1, v2, _ = st.columns([1.2, 1.2, 4])
        conf = v1.selectbox("Confidence level", [0.90, 0.95, 0.99], index=1,
                            format_func=lambda c: f"{c:.0%}", key="var_conf")
        horizon = int(v2.number_input("Horizon (days)", min_value=1, max_value=30, value=1, step=1, key="var_h"))

        val_now = pd.Series({t: shares[t] * price[t] for t in active})
        vr = var_analysis(returns[active], val_now, conf, horizon)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"Portfolio VaR ({conf:.0%}, {horizon}d)", usd(vr["portfolio_var"]))
        k2.metric("VaR as % of value", f"{vr['portfolio_var'] / total:.2%}")
        k3.metric("Sum of standalone VaRs", usd(vr["standalone_sum"]))
        k4.metric("Diversification benefit", usd(vr["diversification_benefit"]))

        tbl = vr["table"].copy()
        tbl.index.name = "Ticker"
        st.dataframe(
            tbl.style.format({"Value ($)": usd, "Weight": "{:.1%}", "Marginal VaR (per $1,000)": "${:,.2f}",
                              "Component VaR ($)": usd, "% of VaR": "{:.1%}", "Incremental VaR ($)": usd,
                              "Standalone VaR ($)": usd}),
            width="stretch",
        )
        st.caption(f"Component VaR adds up to the portfolio VaR ({usd(tbl['Component VaR ($)'].sum())}). "
                   "Stocks whose % of VaR is bigger than their weight add more risk than their size suggests.")

        cl, cr = st.columns([3, 2])
        with cl:
            st.pyplot(plot_var_contribution(vr["table"]))
        with cr:
            with st.expander("What do these measures mean?", expanded=True):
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

    # --------------------------------------------------------------- Stress
    # Code lives in stress_test.py. Placed before the factor tab because that tab calls
    # st.stop() on errors, which would otherwise hide this one.
    with tab_stress:
        try:
            import sys
            from stress_test import render_stress_tab
        except Exception as e:
            st.error(f"Could not load stress_test.py: {type(e).__name__}: {e}")
            st.caption(f"App folder: {Path(__file__).parent} | files: "
                       f"{sorted(p.name for p in Path(__file__).parent.glob('*.py'))}")
            st.exception(e)
        else:
            render_stress_tab(
                active=active, returns=returns[active], weights=res["weights"], total_value=total,
                rf=rf, max_w=max_w, min_w=min_w, mu=res["mu"], cov=res["cov"],
                max_sharpe_fn=max_sharpe, label="Your portfolio",
                factor_weights=(st.session_state.get("factor_result") or {}).get("weights"),
            )

    # --------------------------------------------------------------- Factor
    with tab_factor:
        st.subheader("Fama-French 5-factor exposures and factor-based construction")
        st.caption("Academic daily Fama-French factors (Mkt-RF, SMB, HML, RMW, CMA). Stock returns are converted to excess returns using the daily RF column. Factor data are percentages in the CSV and are converted to decimals by the loader.")

        factor_years = st.columns([1, 2])[0].slider(
            "Factor regression lookback (years)", min_value=1, max_value=10, value=5, step=1,
            help="Limits the available stock and Fama-French observations to the selected trailing period.",
            key="factor_lookback_years",
        )
        ff_path = Path(__file__).parent / "data" / "F-F_Research_Data_5_Factors_2x3_daily.csv"
        if not ff_path.exists():
            ff_path = Path(__file__).parent / "F-F_Research_Data_5_Factors_2x3_daily.csv"

        # Cache the history download so live reruns don't re-download it every tick
        @st.cache_data(show_spinner=False, ttl=3600)
        def get_factor_asset_returns(tickers: tuple, yrs: int) -> pd.DataFrame:
            return fetch_asset_returns(list(tickers), yrs)

        try:
            with st.spinner("Loading Fama-French data, downloading stock returns and estimating HAC regressions..."):
                factor_asset_returns_raw = get_factor_asset_returns(tuple(active), min(factor_years, 10))
                ff_factors_all, ff_rf_all = load_fama_french_data(ff_path)
                ff_latest_date = ff_factors_all.index.max()
                market_latest_date = factor_asset_returns_raw.index.max()
                if ff_latest_date < market_latest_date:
                    st.warning(f"The Fama-French file currently ends on {ff_latest_date:%d %b %Y}, while Yahoo Finance stock prices extend to {market_latest_date:%d %b %Y}. The regression uses only common dates.")
                cutoff = min(market_latest_date, ff_latest_date) - pd.DateOffset(years=factor_years)
                ff_factors_all = ff_factors_all.loc[ff_factors_all.index >= cutoff]
                ff_rf_all = ff_rf_all.loc[ff_rf_all.index >= cutoff]
                factor_asset_returns, factor_returns, factor_rf = prepare_excess_returns(
                    factor_asset_returns_raw, ff_factors_all, ff_rf_all
                )
                # Keep raw total returns for portfolio optimisation; only the
                # regression dependent variable is converted to excess returns.
                factor_asset_returns_total = factor_asset_returns_raw.loc[factor_asset_returns.index]
                betas, factor_diagnostics = estimate_factor_exposures(
                    factor_asset_returns, factor_returns, min_observations=252
                )
        except Exception as e:
            st.error("Fama-French data loading or factor regression failed.")
            st.exception(e)
            st.info("Check that the CSV is committed at data/F-F_Research_Data_5_Factors_2x3_daily.csv and contains Date, Mkt-RF, SMB, HML, RMW, CMA and RF columns.")
            st.stop()

        st.caption(
            f"Regression sample: {factor_asset_returns.index.min():%d %b %Y} to "
            f"{factor_asset_returns.index.max():%d %b %Y} | "
            f"{len(factor_asset_returns):,} daily observations | "
            f"Fama-French source: {ff_path.name} | requested lookback: {factor_years} year(s)."
        )
        st.caption("Model: Rᵢ − RF = α + βₘ(Mkt−RF) + βₛSMB + βₕHML + βᵣRMW + β𝚌CMA + ε. HAC/Newey-West standard errors are used for inference.")

        current_factor_weights = pd.Series(weights, index=weights.index)
        current_exposure = portfolio_factor_exposure(current_factor_weights, betas)
        fc1, fc2 = st.columns([3, 1.4])
        with fc1:
            st.markdown("**Stock-level factor exposures (regression betas)**")
            st.dataframe(betas.style.format("{:.3f}"), width="content")
        with fc2:
            st.markdown("**Current portfolio exposures**")
            st.dataframe(current_exposure.rename("Exposure").to_frame().style.format("{:.3f}"), width="content")
        st.markdown("**Regression diagnostics (HAC/Newey-West)**")
        st.dataframe(factor_diagnostics.style.format({"Alpha (daily)": "{:.4%}", "Alpha (annualised, arithmetic)": "{:.2%}", "R-squared": "{:.3f}", "Adjusted R-squared": "{:.3f}", "Residual volatility (annualised)": "{:.2%}"}), width="stretch")
        with st.expander("How to interpret statistical significance"):
            st.markdown("Each factor p-value tests whether that stock's estimated beta is statistically different from zero. A low p-value is evidence of a non-zero historical exposure, not proof that the exposure will persist. HAC standard errors address heteroskedasticity and autocorrelation in residuals; they do not remove multicollinearity, omitted-variable bias or beta estimation error.")

        st.divider()
        st.markdown("**Construct a factor-aware portfolio**")
        fm1, fm2, fm3 = st.columns([1.2, 1.2, 1.6], vertical_alignment="bottom")
        mode_label = fm1.radio("Construction approach", ["Factor neutral", "Smart beta"], key="factor_mode")
        factor_mode = "neutral" if mode_label == "Factor neutral" else "smart_beta"
        objective = fm2.selectbox("Optimisation objective", ["Minimum volatility", "Maximum Sharpe"], key="factor_objective")
        factor_tolerance = fm3.slider("Exposure tolerance", 0.05, 0.50, 0.15, 0.05, help="Allowed deviation around each target beta.", key="factor_tol")
        target_exposures = {}
        if factor_mode == "smart_beta":
            st.caption("Set desired style-factor tilts. Market (Mkt-RF) exposure is targeted around 1.0.")
            defaults = {"SMB": 0.15, "HML": 0.15, "RMW": 0.15, "CMA": 0.15}
            cols = st.columns(4)
            for col, factor in zip(cols, STYLE_FACTORS):
                target_exposures[factor] = col.number_input(factor, min_value=-1.0, max_value=1.0, value=defaults[factor], step=0.05, key=f"smart_target_{factor}")
        if st.button("Optimise factor portfolio", type="primary", key="run_factor_opt"):
            try:
                # NOTE: the minimum-weight floor is not applied here yet. Add a `min_weight`
                # argument to factor_based.construct_factor_portfolio first (see notes), then
                # pass `min_weight=min_w` below.
                factor_weights, target_factor_exposure, factor_stats = construct_factor_portfolio(
                    factor_asset_returns_total, factor_returns, betas, mode=factor_mode, max_weight=max_w,
                    risk_free_rate=rf, target_exposures=target_exposures,
                    tolerance=factor_tolerance, objective=objective, covariance_method="ledoit_wolf",
                )
                st.session_state["factor_result"] = {
                    "weights": factor_weights, "exposures": target_factor_exposure,
                    "stats": factor_stats, "betas": betas, "factor_returns": factor_returns,
                }
            except Exception as e:
                st.error(str(e))

        factor_result = st.session_state.get("factor_result")
        if factor_result:
            fw, fe, fs = factor_result["weights"], factor_result["exposures"], factor_result["stats"]
            st.markdown("**Factor-optimised portfolio metrics**")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Historical annualised return", f"{fs['Expected return']:.2%}")
            q2.metric("Annual volatility", f"{fs['Volatility']:.2%}")
            q3.metric("Sharpe ratio", f"{fs['Sharpe']:.2f}")
            q4.metric("Covariance estimator", fs["Covariance estimator"])
            factor_weight_table = pd.DataFrame({"Current weight": current_factor_weights, "Factor portfolio weight": fw, "Change": fw - current_factor_weights}).fillna(0)
            rl, rr = st.columns([1, 1])
            with rl:
                st.markdown("**Recommended factor portfolio weights**")
                st.dataframe(factor_weight_table.style.format("{:.2%}"), width="content")
            with rr:
                st.markdown("**Current vs constructed factor exposures**")
                exposure_compare = pd.DataFrame({"Current": current_exposure, "Factor portfolio": fe, "Target": pd.Series(fs["Targets"])})
                st.dataframe(exposure_compare.style.format("{:.3f}"), width="content")
            attribution = factor_attribution(fw, betas, factor_result["factor_returns"])
            st.markdown("**Approximate historical factor contribution**")
            st.dataframe(attribution.style.format({"Exposure": "{:.3f}", "Annual factor return": "{:.2%}", "Estimated contribution": "{:.2%}"}), width="content")
            st.caption("This is a linear beta × average factor-return approximation, not an exact realised portfolio return decomposition or forecast. The optimiser's return estimate is historical arithmetic mean annualised; it is not a prediction.")

    # --------------------------------------------------------------- EGARCH
    with tab_egarch:
        st.subheader("EGARCH(1,1,1): conditional volatility and asymmetric shocks")
        st.caption(
            "EGARCH models the log of conditional variance. It can capture volatility "
            "clustering and an asymmetric response to positive and negative shocks. "
            "Returns are estimated in percentage points internally."
        )

        from egarch_model import fit_egarch, portfolio_return_series, egarch_results_table

        eg1, eg2, eg3 = st.columns([1.2, 1.2, 1.5])
        egarch_distribution_label = eg1.selectbox(
            "Error distribution", ["Student-t", "Normal"], index=0, key="egarch_dist"
        )
        egarch_distribution = "t" if egarch_distribution_label == "Student-t" else "normal"
        egarch_horizon = eg2.selectbox(
            "Forecast horizon (trading days)", [1, 5, 10, 20], index=1, key="egarch_horizon"
        )
        egarch_simulations = int(eg3.selectbox(
            "Forecast simulations", [500, 1000, 2000], index=1, key="egarch_sims"
        ))

        st.markdown("**Model specification**")
        st.latex(
            r"\log(\sigma_t^2)=\omega+\alpha_1"
            r"\left(\frac{|\epsilon_{t-1}|}{\sigma_{t-1}}"
            r"-\sqrt{\frac{2}{\pi}}\right)"
            r"+\gamma_1\frac{\epsilon_{t-1}}{\sigma_{t-1}}"
            r"+\beta_1\log(\sigma_{t-1}^2)"
        )
        st.caption(
            "A negative gamma estimate indicates that negative shocks increase "
            "conditional volatility more than equally sized positive shocks, under "
            "this parameterisation."
        )

        egarch_source = st.radio(
            "Assets to estimate",
            ["Each stock + current portfolio", "Current portfolio only"],
            horizontal=True,
            key="egarch_scope",
        )

        egarch_series = {}
        if egarch_source == "Each stock + current portfolio":
            for ticker in active:
                egarch_series[ticker] = returns[ticker]
        try:
            egarch_series["Current portfolio"] = portfolio_return_series(
                returns[active], weights.reindex(active)
            )
        except Exception as e:
            st.error(f"Could not construct portfolio returns for EGARCH: {e}")

        if st.button("Estimate EGARCH models", type="primary", key="run_egarch"):
            fitted_results = {}
            failures = {}
            progress = st.progress(0.0)
            names_list = list(egarch_series)
            for i, name in enumerate(names_list):
                try:
                    fitted_results[name] = fit_egarch(
                        egarch_series[name],
                        distribution=egarch_distribution,
                        forecast_horizon=egarch_horizon,
                        simulations=egarch_simulations,
                    )
                except Exception as e:
                    failures[name] = str(e)
                progress.progress((i + 1) / max(len(names_list), 1))

            st.session_state["egarch_results"] = fitted_results
            st.session_state["egarch_failures"] = failures
            st.session_state["egarch_settings"] = {
                "distribution": egarch_distribution_label,
                "horizon": egarch_horizon,
            }

        egarch_results = st.session_state.get("egarch_results", {})
        egarch_failures = st.session_state.get("egarch_failures", {})
        egarch_settings = st.session_state.get("egarch_settings", {})

        if egarch_failures:
            with st.expander("Models that could not be estimated", expanded=True):
                for name, message in egarch_failures.items():
                    st.warning(f"{name}: {message}")

        if egarch_results:
            st.caption(
                f"Last successful run: {egarch_settings.get('distribution', 'N/A')} errors, "
                f"{egarch_settings.get('horizon', 'N/A')}-day forecast."
            )
            diag = egarch_results_table(egarch_results)
            st.markdown("**Estimation results and volatility forecasts**")
            st.dataframe(
                diag.style.format({
                    "Log likelihood": "{:.2f}",
                    "AIC": "{:.2f}",
                    "BIC": "{:.2f}",
                    "Omega": "{:.5f}",
                    "Alpha (shock magnitude)": "{:.4f}",
                    "Gamma (asymmetry)": "{:.4f}",
                    "Beta (volatility persistence)": "{:.4f}",
                    "Degrees of freedom": "{:.2f}",
                    "Last conditional annualised volatility": "{:.2%}",
                    "Forecast annualised volatility": "{:.2%}",
                }),
                width="stretch",
            )

            selected_model = st.selectbox(
                "Inspect conditional volatility",
                list(egarch_results.keys()),
                key="egarch_selected_model",
            )
            selected_result = egarch_results[selected_model]
            vol_history = selected_result["conditional_volatility"].to_frame()
            st.line_chart(vol_history, height=300)
            st.caption(
                "Historical conditional volatility is annualised using 252 trading days. "
                "It is a model estimate, not realised future volatility."
            )

            forecast_values = selected_result["forecast_annualised_volatility"]
            forecast_table = pd.DataFrame({
                "Forecast day": np.arange(1, len(forecast_values) + 1),
                "Annualised volatility": forecast_values,
            }).set_index("Forecast day")
            fc_left, fc_right = st.columns([2, 1])
            with fc_left:
                st.markdown("**Forecast volatility by horizon**")
                st.line_chart(forecast_table, height=240)
            with fc_right:
                st.metric(
                    f"{len(forecast_values)}-day forecast annualised volatility",
                    f"{forecast_values[-1]:.2%}",
                )
                st.metric(
                    "Latest conditional annualised volatility",
                    f"{selected_result['conditional_volatility'].iloc[-1]:.2%}",
                )
                gamma = selected_result["gamma"]
                if np.isfinite(gamma):
                    st.metric("Asymmetry coefficient (gamma)", f"{gamma:.4f}")
                    if gamma < 0:
                        st.caption("Negative-shock asymmetry: negative shocks have the larger volatility effect.")
                    elif gamma > 0:
                        st.caption("Positive-shock asymmetry: positive shocks have the larger volatility effect.")
                    else:
                        st.caption("Estimated asymmetry is approximately zero.")

            with st.expander("EGARCH interpretation and limitations"):
                st.markdown(
                    "- **Alpha:** response to the magnitude of the previous standardised shock.\n"
                    "- **Gamma:** sign/asymmetry effect. Its sign interpretation follows the model parameterisation shown above.\n"
                    "- **Beta:** persistence in log conditional variance; values closer to one generally imply slower decay of volatility shocks.\n"
                    "- **Student-t errors:** allow heavier tails than a normal distribution.\n"
                    "- **Forecasts:** multi-day forecasts use simulation. They are conditional on the fitted model and recent data, not guaranteed outcomes.\n"
                    "- **Model risk:** EGARCH does not by itself model cross-asset dependence, jumps, liquidity risk or portfolio tail dependence."
                )
        else:
            st.info(
                "Choose the model settings and click **Estimate EGARCH models** to fit "
                "volatility models using the same daily return history as the MPT analysis."
            )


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
