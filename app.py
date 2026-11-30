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
STRATEGY_COLOURS = {"Current": "#ffffff", "Min Variance": "#4cc9f0", "Max Sharpe": "#ffd60a"}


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


def fetch_returns(tickers: list[str], years: int = 5) -> pd.DataFrame:
    """Download adjusted close prices and return daily simple returns."""
    import yfinance as yf

    prices = yf.download(
        tickers, period=f"{years}y", auto_adjust=True, progress=False
    )["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices[tickers].dropna(how="all").ffill().dropna()
    return prices.pct_change().dropna()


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
def backtest(returns: pd.DataFrame, weights: pd.DataFrame, start_value: float) -> pd.DataFrame:
    """What-if, buy-and-hold: invest start_value on day 1 at each weight set, no later trades."""
    growth = (1 + returns).cumprod()
    values = pd.DataFrame(index=returns.index)
    for name in weights.columns:
        w = weights[name].reindex(returns.columns).values
        values[name] = (growth * w).sum(axis=1) * start_value
    first = returns.index[0] - pd.Timedelta(days=1)
    start_row = pd.DataFrame({c: [start_value] for c in values.columns}, index=[first])
    return pd.concat([start_row, values])


def backtest_stats(values: pd.DataFrame) -> pd.DataFrame:
    rets = values.pct_change().dropna()
    years = (values.index[-1] - values.index[0]).days / 365.25
    ratio = values.iloc[-1] / values.iloc[0]
    return pd.DataFrame({
        "Final value": values.iloc[-1],
        "Total return": ratio - 1,
        "CAGR": ratio ** (1 / years) - 1,
        "Volatility": rets.std() * np.sqrt(TRADING_DAYS),
        "Max drawdown": (values / values.cummax() - 1).min(),
    })


def out_of_sample(returns, w_cur, rf, max_weight, start_value, split=0.5):
    """Pick weights using the first part of history only, then test on the unseen rest."""
    cut = int(len(returns) * split)
    train, test = returns.iloc[:cut], returns.iloc[cut:]
    mu, cov = annual_stats(train)
    w = pd.DataFrame(
        {"Current": w_cur, "Min Variance": min_variance(mu, cov, max_weight),
         "Max Sharpe": max_sharpe(mu, cov, rf, max_weight)},
        index=returns.columns,
    )
    values = backtest(test, w, start_value)
    return {"values": values, "stats": backtest_stats(values), "weights": w,
            "fit_end": train.index[-1], "test_start": test.index[0]}


def run_analysis(
    portfolio_path=DEFAULT_PORTFOLIO, years=5, rf=0.04, max_weight=1.0, returns=None
) -> dict:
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
            "Current": portfolio_perf(w_cur, mu, cov, rf),
            "Min Variance": portfolio_perf(w_min, mu, cov, rf),
            "Max Sharpe": portfolio_perf(w_sharpe, mu, cov, rf),
        },
        index=["Return", "Volatility", "Sharpe"],
    ).T

    weights = pd.DataFrame(
        {"Current": w_cur, "Min Variance": w_min, "Max Sharpe": w_sharpe}, index=tickers
    )
    total_value = holdings["market_value"].sum()
    weights["Rebalance to Max Sharpe ($)"] = (weights["Max Sharpe"] - weights["Current"]) * total_value

    r = returns[tickers]
    w_df = pd.DataFrame({"Current": w_cur, "Min Variance": w_min, "Max Sharpe": w_sharpe}, index=tickers)
    bt_values = backtest(r, w_df, total_value)
    try:
        oos = out_of_sample(r, w_cur, rf, max_weight, total_value)
    except RuntimeError:
        oos = None

    return {
        "holdings": holdings,
        "backtest": bt_values,
        "bt_stats": backtest_stats(bt_values),
        "oos": oos,
        "returns": returns,
        "mu": mu,
        "cov": cov,
        "corr": returns[tickers].corr(),
        "summary": summary,
        "weights": weights,
        "frontier": efficient_frontier(mu, cov, max_weight),
        "random": random_portfolios(mu, cov, rf),
        "rf": rf,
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
    for c in ["Current", "Min Variance", "Max Sharpe"]:
        out[c] = out[c].map("{:.1%}".format)
    out["Rebalance to Max Sharpe ($)"] = out["Rebalance to Max Sharpe ($)"].map(lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}")
    return out


def plot_results(res: dict, save: bool = False):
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
            ("Current", "o", "#ffffff", 100),
            ("Min Variance", "D", "#4cc9f0", 100),
            ("Max Sharpe", "*", "#ffd60a", 300),
        ]
        for name, marker, colour, size in styles:
            ax.scatter(s.loc[name, "Volatility"], s.loc[name, "Return"], marker=marker,
                       c=colour, s=size, edgecolors=BG, linewidths=1.2, label=name, zorder=5)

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


def format_bt_stats(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Final value"] = out["Final value"].map("${:,.0f}".format)
    for c in ["Total return", "CAGR", "Volatility", "Max drawdown"]:
        out[c] = out[c].map("{:.1%}".format)
    return out


BT_STYLE = {"Final value": "${:,.0f}", "Total return": "{:.1%}", "CAGR": "{:.1%}",
            "Volatility": "{:.1%}", "Max drawdown": "{:.1%}"}


def plot_backtest(values: pd.DataFrame, title: str, save_path: str | None = None):
    """Growth of the portfolio value under each weight set, dark mode."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    with plt.rc_context(DARK_RC):
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for name in values.columns:
            ax.plot(values.index, values[name], lw=2.2, color=STRATEGY_COLOURS.get(name),
                    label=f"{name}: ${values[name].iloc[-1]:,.0f}")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v/1000:,.0f}k"))
        ax.set_ylabel("Portfolio value")
        ax.set_title(title, fontsize=13, pad=10)
        ax.grid(alpha=0.5)
        leg = ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="upper left")
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(exist_ok=True)
            fig.savefig(save_path, dpi=150)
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
    print("\n=== What-if: same money, suggested weights (full period, in-sample) ===\n",
          format_bt_stats(res["bt_stats"]))
    if res["oos"]:
        print(f"\n=== Out-of-sample: weights fitted up to {res['oos']['fit_end']:%Y-%m-%d}, "
              f"tested from {res['oos']['test_start']:%Y-%m-%d} ===\n", format_bt_stats(res["oos"]["stats"]))

    plot_results(res, save=a.save)
    plot_backtest(res["backtest"], "What if you had started with the suggested weights? (in-sample)",
                  "outputs/whatif_in_sample.png" if a.save else None)
    if res["oos"]:
        plot_backtest(res["oos"]["values"], "Out-of-sample: weights fitted on earlier data only",
                      "outputs/whatif_out_of_sample.png" if a.save else None)
    plt.show()


# --------------------------------------------------------------------------- #
# Streamlit page (used automatically when run with `streamlit run app.py`)
# --------------------------------------------------------------------------- #
def run_streamlit():
    import streamlit as st

    st.set_page_config(page_title="Portfolio MPT Analysis", layout="wide")
    st.title("Portfolio Analysis: Modern Portfolio Theory")

    st.sidebar.header("Settings")
    years = st.sidebar.slider("Years of history", 1, 10, 5)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.04, 0.005, format="%.3f")
    max_w = st.sidebar.slider("Max weight per stock", 0.10, 1.00, 0.30, 0.05)

    # ---- Step 1: portfolio file (shown first, needs no internet) ----
    st.caption(f"Portfolio file: `{DEFAULT_PORTFOLIO}`")
    if not DEFAULT_PORTFOLIO.exists():
        st.error("data/portfolio.csv was not found. Create a folder named `data` next to app.py "
                 "and put portfolio.csv inside it.")
        st.stop()
    try:
        holdings = load_portfolio()
    except Exception as e:
        st.error(f"portfolio.csv could not be read (is it empty or missing columns?): {e}")
        st.stop()

    st.subheader("Holdings")
    c1, c2, c3 = st.columns(3)
    c1.metric("Market value", f"${holdings['market_value'].sum():,.0f}")
    c2.metric("Total gain", f"${holdings['gain'].sum():,.0f}")
    c3.metric("Largest position", f"{holdings['weight'].idxmax()} ({holdings['weight'].max():.0%})")
    st.dataframe(
        holdings[["company", "shares", "purchase_price", "current_price", "market_value", "gain_pct", "weight"]]
        .style.format({"purchase_price": "${:,.2f}", "current_price": "${:,.2f}",
                       "market_value": "${:,.0f}", "gain_pct": "{:.0%}", "weight": "{:.1%}"}),
        width="stretch",
    )

    # ---- Step 2: price download + MPT (can be slow or fail; says so) ----
    @st.cache_data(show_spinner=False, ttl=3600)
    def get_returns(tickers: tuple, yrs: int) -> pd.DataFrame:
        return fetch_returns(list(tickers), yrs)

    try:
        with st.spinner("Downloading price history from Yahoo Finance (can take up to a minute)..."):
            returns = get_returns(tuple(holdings.index), years)
        with st.spinner("Running optimisation..."):
            res = run_analysis(years=years, rf=rf, max_weight=max_w, returns=returns)
    except Exception as e:
        st.error("Price download or analysis failed. Holdings above are loaded from your CSV, "
                 "but the MPT results need price history.")
        st.exception(e)
        st.info("Yahoo Finance sometimes rate-limits cloud servers. Wait a minute and use "
                "**Rerun** from the menu (top right).")
        st.stop()

    st.subheader("Current vs optimised portfolios")
    st.dataframe(res["summary"].style.format({"Return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}"}),
                 width="stretch")

    left, right = st.columns([3, 2])
    with left:
        st.pyplot(plot_results(res))
    with right:
        st.markdown("**Weights and suggested rebalance**")
        st.dataframe(
            res["weights"].style.format({"Current": "{:.1%}", "Min Variance": "{:.1%}",
                                         "Max Sharpe": "{:.1%}", "Rebalance to Max Sharpe ($)": lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"}),
            width="stretch",
        )

    st.subheader("What if you had rebalanced?")
    st.caption(f"Starts with your current total value (${holdings['market_value'].sum():,.0f}) invested on day 1 "
               "in each weight set and held with no further trades. 'Current' means today's mix.")
    tab_in, tab_out = st.tabs(["In-sample (full period)", "Out-of-sample (more realistic)"])
    with tab_in:
        bs = res["bt_stats"]
        gap = bs.loc["Max Sharpe", "Final value"] - bs.loc["Current", "Final value"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Current mix would be", f"${bs.loc['Current', 'Final value']:,.0f}")
        m2.metric("Max Sharpe weights would be", f"${bs.loc['Max Sharpe', 'Final value']:,.0f}",
                  f"{'+' if gap >= 0 else '-'}${abs(gap):,.0f} vs current")
        m3.metric("Min Variance weights would be", f"${bs.loc['Min Variance', 'Final value']:,.0f}")
        st.pyplot(plot_backtest(res["backtest"], "What if you had started with the suggested weights?"))
        st.dataframe(bs.style.format(BT_STYLE), width="stretch")
        st.warning("These weights were chosen using this same price history, so the result looks better than "
                   "it could have in real life (look-ahead bias). See the out-of-sample tab for a fairer test.")
    with tab_out:
        oos = res["oos"]
        if oos is None:
            st.info("Out-of-sample test could not be run for these settings.")
        else:
            st.caption(f"Weights chosen using data up to {oos['fit_end']:%d %b %Y} only, then tested from "
                       f"{oos['test_start']:%d %b %Y} on prices the optimiser never saw.")
            st.pyplot(plot_backtest(oos["values"], "Out-of-sample: weights fitted on earlier data only"))
            st.dataframe(oos["stats"].style.format(BT_STYLE), width="stretch")
            st.dataframe(oos["weights"].style.format("{:.1%}"), width="stretch")
            st.caption("Past performance does not predict future results. Not financial advice.")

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
