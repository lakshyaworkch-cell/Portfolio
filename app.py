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
    from factor_based import (fetch_factor_returns, estimate_factor_exposures,
    from factor_based import (fetch_asset_returns, fetch_factor_returns, estimate_factor_exposures,
portfolio_factor_exposure, factor_attribution,
construct_factor_portfolio, STYLE_FACTORS)

@@ -671,16 +671,38 @@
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
            with st.spinner("Downloading factor-proxy history and estimating exposures..."):
                factor_returns = fetch_factor_returns(years)
                factor_returns = factor_returns.loc[factor_returns.index.intersection(returns.index)]
                betas, factor_diagnostics = estimate_factor_exposures(returns[active], factor_returns)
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
