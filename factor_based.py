"""Factor-based portfolio construction: exposure, neutrality and smart beta.

Factor proxies are liquid ETF spreads, not pure academic factor-mimicking portfolios.
The regression estimates each stock's sensitivity to these proxy return series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252
FACTOR_TICKERS = {
    "Market": ("SPY", None),
    "Size": ("IWM", "SPY"),
    "Value": ("IWD", "IWF"),
    "Momentum": ("MTUM", "SPY"),
    "Quality": ("QUAL", "SPY"),
    "Low Volatility": ("USMV", "SPY"),
}
STYLE_FACTORS = ["Size", "Value", "Momentum", "Quality", "Low Volatility"]


def fetch_factor_returns(years: int = 5) -> pd.DataFrame:
    """Download daily factor-proxy returns from Yahoo Finance."""
    import yfinance as yf

    tickers = sorted({t for pair in FACTOR_TICKERS.values() for t in pair if t})
    raw = yf.download(tickers, period=f"{years}y", auto_adjust=True,
                      progress=False, threads=True)
    if raw.empty:
        raise ValueError("Yahoo Finance returned no factor-proxy price data.")
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.reindex(columns=tickers).ffill()
    asset_returns = prices.pct_change()
    factors = pd.DataFrame(index=asset_returns.index)
    for factor, (long_ticker, short_ticker) in FACTOR_TICKERS.items():
        if short_ticker is None:
            factors[factor] = asset_returns[long_ticker]
        else:
            factors[factor] = asset_returns[long_ticker] - asset_returns[short_ticker]
    return factors.replace([np.inf, -np.inf], np.nan).dropna(how="any")


def estimate_factor_exposures(asset_returns: pd.DataFrame,
                              factor_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """OLS exposure estimates with intercept; returns (betas, diagnostics)."""
    common = asset_returns.index.intersection(factor_returns.index)
    ydf = asset_returns.loc[common]
    xdf = factor_returns.loc[common]
    rows, diagnostics = {}, {}
    X = np.column_stack([np.ones(len(xdf)), xdf.to_numpy(dtype=float)])
    for ticker in ydf.columns:
        y = ydf[ticker].to_numpy(dtype=float)
        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
        if valid.sum() < max(60, X.shape[1] * 5):
            raise ValueError(f"Not enough overlapping observations to estimate {ticker} factor exposures.")
        coef, _, _, _ = np.linalg.lstsq(X[valid], y[valid], rcond=None)
        fitted = X[valid] @ coef
        resid = y[valid] - fitted
        denom = np.sum((y[valid] - y[valid].mean()) ** 2)
        r2 = 1 - np.sum(resid ** 2) / denom if denom > 0 else np.nan
        rows[ticker] = coef[1:]
        diagnostics[ticker] = {"Alpha (daily)": coef[0], "R-squared": r2,
                               "Observations": int(valid.sum())}
    betas = pd.DataFrame.from_dict(rows, orient="index", columns=xdf.columns)
    return betas, pd.DataFrame.from_dict(diagnostics, orient="index")


def portfolio_factor_exposure(weights: pd.Series, betas: pd.DataFrame) -> pd.Series:
    aligned = weights.reindex(betas.index).fillna(0.0)
    return betas.mul(aligned, axis=0).sum(axis=0)


def factor_attribution(weights: pd.Series, betas: pd.DataFrame,
                        factor_returns: pd.DataFrame) -> pd.DataFrame:
    """Approximate annual factor-return attribution: portfolio beta x factor mean."""
    exposure = portfolio_factor_exposure(weights, betas)
    annual_factor_premium = factor_returns.mean() * TRADING_DAYS
    out = pd.DataFrame({"Exposure": exposure,
                        "Annual factor return": annual_factor_premium,
                        "Estimated contribution": exposure * annual_factor_premium})
    out.loc["Total factor contribution"] = [np.nan, np.nan, out["Estimated contribution"].sum()]
    return out


def construct_factor_portfolio(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    betas: pd.DataFrame,
    mode: str = "neutral",
    max_weight: float = 0.30,
    risk_free_rate: float = 0.04,
    target_exposures: dict[str, float] | None = None,
    tolerance: float = 0.10,
    objective: str = "Minimum volatility",
) -> tuple[pd.Series, pd.Series, dict]:
    """Long-only factor-constrained optimiser.

    neutral: market beta targets 1.0; all style-factor betas target 0.0.
    smart_beta: market beta targets 1.0; style targets use supplied values.
    Factor constraints are implemented as exposure bands target +/- tolerance.
    """
    tickers = list(asset_returns.columns)
    betas = betas.reindex(tickers)
    if len(tickers) < 2:
        raise ValueError("At least two assets are required.")
    if max_weight * len(tickers) < 1 - 1e-9:
        raise ValueError(f"Max weight must be at least {1 / len(tickers):.1%} for {len(tickers)} assets.")
    common = asset_returns.index.intersection(factor_returns.index)
    R = asset_returns.loc[common, tickers].dropna()
    mu = R.mean().to_numpy() * TRADING_DAYS
    cov = R.cov().to_numpy() * TRADING_DAYS
    # Small diagonal ridge improves numerical stability for highly correlated assets.
    cov = cov + np.eye(len(tickers)) * 1e-8
    B = betas.to_numpy(dtype=float)
    factor_names = list(betas.columns)

    if mode == "neutral":
        targets = {f: 0.0 for f in STYLE_FACTORS}
        targets["Market"] = 1.0
    elif mode == "smart_beta":
        defaults = {"Market": 1.0, "Size": 0.15, "Value": 0.15,
                    "Momentum": 0.20, "Quality": 0.20, "Low Volatility": 0.15}
        targets = {**defaults, **(target_exposures or {})}
    else:
        raise ValueError("mode must be 'neutral' or 'smart_beta'.")
    target_vec = np.array([targets.get(f, 0.0) for f in factor_names], dtype=float)
    tol_vec = np.full(len(factor_names), float(tolerance))
    tol_vec[factor_names.index("Market")] = max(float(tolerance), 0.10)

    def risk(w):
        return float(w @ cov @ w)

    def neg_sharpe(w):
        vol = np.sqrt(max(risk(w), 1e-16))
        return -float((w @ mu - risk_free_rate) / vol)

    obj = risk if objective == "Minimum volatility" else neg_sharpe
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    for j in range(B.shape[1]):
        constraints.append({"type": "ineq", "fun": lambda w, j=j: (B.T @ w)[j] - (target_vec[j] - tol_vec[j])})
        constraints.append({"type": "ineq", "fun": lambda w, j=j: (target_vec[j] + tol_vec[j]) - (B.T @ w)[j]})
    x0 = np.repeat(1 / len(tickers), len(tickers))
    result = minimize(obj, x0, method="SLSQP", bounds=[(0.0, max_weight)] * len(tickers),
                      constraints=constraints, options={"maxiter": 2000, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError("Factor-constrained optimisation failed: " + result.message +
                           ". Try a wider factor tolerance or higher maximum stock weight.")
    weights = pd.Series(result.x, index=tickers, name="Factor portfolio weight")
    exposures = portfolio_factor_exposure(weights, betas)
    stats = {"Expected return": float(weights.to_numpy() @ mu),
             "Volatility": float(np.sqrt(risk(weights.to_numpy()))),
             "Sharpe": float((weights.to_numpy() @ mu - risk_free_rate) /
                             max(np.sqrt(risk(weights.to_numpy())), 1e-12)),
             "Mode": mode, "Objective": objective, "Targets": targets,
             "Tolerance": tolerance}
    return weights, exposures, stats

