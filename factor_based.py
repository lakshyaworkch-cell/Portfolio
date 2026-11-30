"""Factor-based portfolio construction using Yahoo Finance ETF proxies.

This module provides:
- Flexible historical lookback (1-10 years, configurable by caller)
- Daily ETF-proxy factor returns
- OLS stock-level factor exposures and regression diagnostics
- Portfolio-level factor exposures and approximate factor attribution
- Long-only factor-neutral and smart-beta optimisation

Important: ETF spreads are investable proxies, not pure academic factor portfolios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252

# Market is represented by SPY. Style factors are long-short ETF return spreads.
FACTOR_TICKERS = {
    "Market": ("SPY", None),
    "Size": ("IWM", "SPY"),
    "Value": ("IWD", "IWF"),
    "Momentum": ("MTUM", "SPY"),
    "Quality": ("QUAL", "SPY"),
    "Low Volatility": ("USMV", "SPY"),
}
STYLE_FACTORS = ["Size", "Value", "Momentum", "Quality", "Low Volatility"]


def _download_close(tickers: list[str], years: int) -> pd.DataFrame:
    """Download auto-adjusted close prices with yfinance's varying column layouts."""
    if not isinstance(years, int) or not 1 <= years <= 10:
        raise ValueError("years must be an integer between 1 and 10.")

    import yfinance as yf

    tickers = list(dict.fromkeys(str(t).upper().strip() for t in tickers))
    raw = yf.download(
        tickers=tickers,
        period=f"{years}y",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no price data. Try again later.")

    if isinstance(raw.columns, pd.MultiIndex):
        # Standard yfinance layout: (Price field, Ticker). Also handle reversed levels.
        if "Close" in raw.columns.get_level_values(0):
            prices = raw.xs("Close", axis=1, level=0)
        elif "Close" in raw.columns.get_level_values(1):
            prices = raw.xs("Close", axis=1, level=1)
        else:
            raise ValueError("Yahoo Finance response did not contain Close prices.")
    else:
        if "Close" not in raw.columns:
            raise ValueError("Yahoo Finance response did not contain a Close column.")
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.reindex(columns=tickers)
    prices = prices.dropna(how="all").ffill()
    return prices


def fetch_asset_returns(tickers: list[str], years: int = 5) -> pd.DataFrame:
    """Fetch portfolio-stock daily simple returns for the requested lookback."""
    prices = _download_close(tickers, years)
    returns = prices.pct_change(fill_method=None)
    return returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")


def fetch_factor_returns(years: int = 5) -> pd.DataFrame:
    """Download factor-proxy ETF prices and construct daily factor returns.

    Factor definitions:
      Market         = SPY return
      Size           = IWM return - SPY return
      Value          = IWD return - IWF return
      Momentum       = MTUM return - SPY return
      Quality        = QUAL return - SPY return
      Low Volatility = USMV return - SPY return
    """
    tickers = sorted({ticker for pair in FACTOR_TICKERS.values() for ticker in pair if ticker})
    prices = _download_close(tickers, years)
    etf_returns = prices.pct_change(fill_method=None)

    factors = pd.DataFrame(index=etf_returns.index)
    for factor, (long_ticker, short_ticker) in FACTOR_TICKERS.items():
        if long_ticker not in etf_returns.columns:
            raise ValueError(f"Missing Yahoo Finance price history for {long_ticker}.")
        if short_ticker is None:
            factors[factor] = etf_returns[long_ticker]
        else:
            if short_ticker not in etf_returns.columns:
                raise ValueError(f"Missing Yahoo Finance price history for {short_ticker}.")
            factors[factor] = etf_returns[long_ticker] - etf_returns[short_ticker]

    factors = factors.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if factors.empty:
        raise ValueError("No overlapping observations were available for all factor ETFs.")
    return factors


def estimate_factor_exposures(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate daily OLS factor betas for each stock.

    Returns (betas, diagnostics). Regression includes an intercept. Standard errors
    and p-values are not calculated in this implementation.
    """
    common = asset_returns.index.intersection(factor_returns.index)
    if len(common) == 0:
        raise ValueError("No overlapping dates between stock returns and factor returns.")

    ydf = asset_returns.loc[common].sort_index()
    xdf = factor_returns.loc[common].sort_index()
    rows: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict] = {}

    x_values = xdf.to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(xdf)), x_values])
    required = max(min_observations, X.shape[1] * 5)

    for ticker in ydf.columns:
        y = ydf[ticker].to_numpy(dtype=float)
        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
        n_obs = int(valid.sum())
        if n_obs < required:
            raise ValueError(
                f"Only {n_obs} overlapping observations for {ticker}; "
                f"at least {required} are required. Try a longer lookback."
            )

        coef, _, rank, _ = np.linalg.lstsq(X[valid], y[valid], rcond=None)
        fitted = X[valid] @ coef
        residuals = y[valid] - fitted
        total_ss = np.sum((y[valid] - y[valid].mean()) ** 2)
        r_squared = 1.0 - np.sum(residuals ** 2) / total_ss if total_ss > 0 else np.nan

        rows[ticker] = coef[1:]
        diagnostics[ticker] = {
            "Alpha (daily)": float(coef[0]),
            "Alpha (annualised, approx.)": float(coef[0] * TRADING_DAYS),
            "R-squared": float(r_squared),
            "Observations": n_obs,
            "Regression rank": int(rank),
        }

    betas = pd.DataFrame.from_dict(rows, orient="index", columns=xdf.columns)
    diagnostic_df = pd.DataFrame.from_dict(diagnostics, orient="index")
    return betas, diagnostic_df


def portfolio_factor_exposure(weights: pd.Series, betas: pd.DataFrame) -> pd.Series:
    """Calculate portfolio factor beta as the weighted sum of constituent betas."""
    aligned = weights.reindex(betas.index).fillna(0.0)
    return betas.mul(aligned, axis=0).sum(axis=0)


def factor_attribution(
    weights: pd.Series,
    betas: pd.DataFrame,
    factor_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Approximate annual factor-return contribution (exposure x factor premium)."""
    exposure = portfolio_factor_exposure(weights, betas)
    annual_factor_premium = factor_returns.mean() * TRADING_DAYS
    result = pd.DataFrame({
        "Exposure": exposure,
        "Annual factor return": annual_factor_premium,
        "Estimated contribution": exposure * annual_factor_premium,
    })
    result.loc["Total factor contribution"] = [
        np.nan, np.nan, result["Estimated contribution"].sum()
    ]
    return result


def construct_factor_portfolio(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    betas: pd.DataFrame,
    mode: str = "neutral",
    max_weight: float = 0.30,
    risk_free_rate: float = 0.04,
    target_exposures: dict[str, float] | None = None,
    tolerance: float = 0.15,
    objective: str = "Minimum volatility",
) -> tuple[pd.Series, pd.Series, dict]:
    """Optimise long-only portfolio weights subject to factor exposure bands.

    neutral: Market beta target 1.0; all style factor targets 0.0.
    smart_beta: Market beta target 1.0; style targets are user-configurable.
    Each exposure must lie within target +/- tolerance.
    """
    if mode not in {"neutral", "smart_beta"}:
        raise ValueError("mode must be 'neutral' or 'smart_beta'.")
    if objective not in {"Minimum volatility", "Maximum Sharpe"}:
        raise ValueError("Unsupported optimisation objective.")
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be greater than 0 and no more than 1.")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative.")

    tickers = list(asset_returns.columns)
    if len(tickers) < 2:
        raise ValueError("At least two assets are required.")
    if max_weight * len(tickers) < 1 - 1e-9:
        raise ValueError(
            f"Maximum weight must be at least {1 / len(tickers):.1%} "
            f"for a {len(tickers)}-stock portfolio."
        )

    common = asset_returns.index.intersection(factor_returns.index)
    aligned_returns = asset_returns.loc[common, tickers].dropna(how="any")
    if len(aligned_returns) < 60:
        raise ValueError("At least 60 overlapping daily return observations are required for optimisation.")

    mu = aligned_returns.mean().to_numpy() * TRADING_DAYS
    cov = aligned_returns.cov().to_numpy() * TRADING_DAYS
    cov = cov + np.eye(len(tickers)) * 1e-8

    betas_aligned = betas.reindex(tickers)
    if betas_aligned.isna().any().any():
        raise ValueError("Factor beta estimates are missing for one or more selected stocks.")
    B = betas_aligned.to_numpy(dtype=float)
    factor_names = list(betas_aligned.columns)

    defaults = {
        "Market": 1.0,
        "Size": 0.15,
        "Value": 0.15,
        "Momentum": 0.20,
        "Quality": 0.20,
        "Low Volatility": 0.15,
    }
    if mode == "neutral":
        targets = {name: 0.0 for name in STYLE_FACTORS}
        targets["Market"] = 1.0
    else:
        targets = {**defaults, **(target_exposures or {})}

    target_vec = np.array([targets.get(name, 0.0) for name in factor_names], dtype=float)
    tolerance_vec = np.full(len(factor_names), float(tolerance))
    if "Market" in factor_names:
        tolerance_vec[factor_names.index("Market")] = max(float(tolerance), 0.10)

    def variance(weights: np.ndarray) -> float:
        return float(weights @ cov @ weights)

    def negative_sharpe(weights: np.ndarray) -> float:
        volatility = np.sqrt(max(variance(weights), 1e-16))
        return -float((weights @ mu - risk_free_rate) / volatility)

    objective_fn = variance if objective == "Minimum volatility" else negative_sharpe
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    for j in range(B.shape[1]):
        constraints.append({
            "type": "ineq",
            "fun": lambda w, j=j: (B.T @ w)[j] - (target_vec[j] - tolerance_vec[j]),
        })
        constraints.append({
            "type": "ineq",
            "fun": lambda w, j=j: (target_vec[j] + tolerance_vec[j]) - (B.T @ w)[j],
        })

    initial = np.repeat(1.0 / len(tickers), len(tickers))
    result = minimize(
        objective_fn,
        initial,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * len(tickers),
        constraints=constraints,
        options={"maxiter": 2500, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(
            "Factor-constrained optimisation failed: " + result.message
            + ". Try increasing exposure tolerance, raising the maximum stock weight, "
            "or using a broader stock universe."
        )

    weights = pd.Series(result.x, index=tickers, name="Factor portfolio weight")
    exposures = portfolio_factor_exposure(weights, betas_aligned)
    portfolio_return = float(weights.to_numpy() @ mu)
    portfolio_volatility = float(np.sqrt(variance(weights.to_numpy())))
    stats = {
        "Expected return": portfolio_return,
        "Volatility": portfolio_volatility,
        "Sharpe": (portfolio_return - risk_free_rate) / max(portfolio_volatility, 1e-12),
        "Mode": mode,
        "Objective": objective,
        "Targets": targets,
        "Tolerance": tolerance,
        "Optimiser message": str(result.message),
    }
    return weights, exposures, stats
