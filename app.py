"""Factor-based portfolio construction using Yahoo Finance ETF proxies.

This module provides:
- Flexible historical lookback (1-10 years, configurable by caller)
- Daily ETF-proxy factor returns (optionally market-neutralised)
- OLS stock-level factor exposures with Newey-West (HAC) t-stats and diagnostics
- Portfolio-level factor exposures and approximate factor attribution
- Long-only factor-neutral and smart-beta optimisation

Important: ETF spreads are investable proxies, not pure academic factor portfolios.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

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

DEFAULT_TARGETS = {
    "Market": 1.0,
    "Size": 0.15,
    "Value": 0.15,
    "Momentum": 0.20,
    "Quality": 0.20,
    "Low Volatility": 0.15,
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _validate_years(years) -> int:
    # bool is a subclass of int, so reject it explicitly; accept numpy integers.
    if isinstance(years, bool) or not isinstance(years, (int, np.integer)) or not 1 <= years <= 10:
        raise ValueError("years must be an integer between 1 and 10.")
    return int(years)


def _download_close(tickers: list[str], years: int) -> pd.DataFrame:
    """Download auto-adjusted close prices with yfinance's varying column layouts."""
    years = _validate_years(years)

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

    # Fail loudly on bad/delisted tickers instead of letting a later dropna(how="any")
    # wipe out every row and produce a confusing "no data" error.
    missing = [t for t in tickers if prices[t].dropna().empty]
    if missing:
        raise ValueError("No Yahoo Finance price history for: " + ", ".join(missing))

    # Cap forward-fill so a stale/delisted series doesn't produce months of fake 0% returns.
    return prices.dropna(how="all").ffill(limit=5)


def fetch_asset_returns(tickers: list[str], years: int = 5) -> pd.DataFrame:
    """Fetch portfolio-stock daily simple returns for the requested lookback."""
    prices = _download_close(tickers, years)
    returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    complete = returns.dropna(how="any")

    # A recently listed stock silently truncates the sample for every other stock.
    counts = returns.notna().sum()
    if len(complete) < 0.8 * counts.max():
        warnings.warn(
            f"Sample truncated to {len(complete)} days because {counts.idxmin()} only has "
            f"{counts.min()} observations (longest series: {counts.max()}).",
            stacklevel=2,
        )
    return complete


def fetch_factor_returns(years: int = 5, neutralise_market: bool = False) -> pd.DataFrame:
    """Download factor-proxy ETF prices and construct daily factor returns.

    Factor definitions:
      Market         = SPY return
      Size           = IWM return - SPY return
      Value          = IWD return - IWF return
      Momentum       = MTUM return - SPY return
      Quality        = QUAL return - SPY return
      Low Volatility = USMV return - SPY return

    These spreads are NOT market-neutral (e.g. USMV has a beta of ~0.7-0.8 to SPY, so
    USMV - SPY carries a large negative market beta). With ``neutralise_market=True`` each
    style spread is beta-hedged against SPY (spread - beta * SPY, beta estimated in-sample),
    which makes the style betas cleaner to interpret and less collinear with Market.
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

    if neutralise_market:
        mkt = factors["Market"]
        for name in STYLE_FACTORS:
            hedge = factors[name].cov(mkt) / mkt.var()
            factors[name] = factors[name] - hedge * mkt
    return factors


# --------------------------------------------------------------------------- #
# Exposure estimation
# --------------------------------------------------------------------------- #
def _newey_west_cov(X: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West HAC covariance of OLS coefficients (Bartlett kernel)."""
    n, k = X.shape
    xe = X * resid[:, None]
    S = xe.T @ xe
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = xe[lag:].T @ xe[:-lag]
        S += weight * (gamma + gamma.T)
    bread = np.linalg.pinv(X.T @ X)
    return (n / max(n - k, 1)) * bread @ S @ bread


def estimate_factor_exposures(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate daily OLS factor betas for each stock.

    Returns (betas, diagnostics). Regression includes an intercept. Diagnostics include
    Newey-West (HAC) t-statistics for the alpha and each factor beta.
    """
    common = asset_returns.index.intersection(factor_returns.index)
    if len(common) == 0:
        raise ValueError("No overlapping dates between stock returns and factor returns.")

    ydf = asset_returns.loc[common].sort_index()
    xdf = factor_returns.loc[common].sort_index()
    factor_names = list(xdf.columns)

    # Highly collinear factors make individual betas unstable.
    std = (xdf - xdf.mean()) / xdf.std(ddof=0).replace(0, np.nan)
    if std.notna().all().all():
        cond = float(np.linalg.cond(std.to_numpy(dtype=float)))
        if cond > 30:
            warnings.warn(
                f"Factor returns are highly collinear (condition number {cond:.0f}); "
                "individual betas may be unstable. Consider neutralise_market=True.",
                stacklevel=2,
            )

    X = np.column_stack([np.ones(len(xdf)), xdf.to_numpy(dtype=float)])
    k = X.shape[1]
    required = max(min_observations, k * 5)

    rows: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict] = {}

    for ticker in ydf.columns:
        y = ydf[ticker].to_numpy(dtype=float)
        valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
        n_obs = int(valid.sum())
        if n_obs < required:
            raise ValueError(
                f"Only {n_obs} overlapping observations for {ticker}; "
                f"at least {required} are required. Try a longer lookback."
            )

        Xv, yv = X[valid], y[valid]
        coef, _, rank, _ = np.linalg.lstsq(Xv, yv, rcond=None)
        if rank < k:
            raise ValueError(
                f"Factor matrix is rank-deficient for {ticker} (rank {rank} < {k}); "
                "two or more factors are perfectly collinear."
            )

        resid = yv - Xv @ coef
        total_ss = np.sum((yv - yv.mean()) ** 2)
        r2 = 1.0 - np.sum(resid ** 2) / total_ss if total_ss > 0 else np.nan
        adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / (n_obs - k) if np.isfinite(r2) else np.nan

        lags = int(np.floor(4 * (n_obs / 100.0) ** (2.0 / 9.0)))
        se = np.sqrt(np.clip(np.diag(_newey_west_cov(Xv, resid, lags)), 0.0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            tstats = np.where(se > 0, coef / se, np.nan)

        rows[ticker] = coef[1:]
        record = {
            "Alpha (daily)": float(coef[0]),
            "Alpha (annualised, approx.)": float(coef[0] * TRADING_DAYS),
            "Alpha t-stat (HAC)": float(tstats[0]),
            "R-squared": float(r2),
            "Adj. R-squared": float(adj_r2),
            "Residual vol (annualised)": float(resid.std(ddof=k) * np.sqrt(TRADING_DAYS)),
            "Observations": n_obs,
            "Regression rank": int(rank),
        }
        for name, t in zip(factor_names, tstats[1:]):
            record[f"t({name})"] = float(t)
        diagnostics[ticker] = record

    betas = pd.DataFrame.from_dict(rows, orient="index", columns=factor_names)
    return betas, pd.DataFrame.from_dict(diagnostics, orient="index")


def portfolio_factor_exposure(weights: pd.Series, betas: pd.DataFrame) -> pd.Series:
    """Calculate portfolio factor beta as the weighted sum of constituent betas."""
    aligned = weights.reindex(betas.index).fillna(0.0)
    return betas.mul(aligned, axis=0).sum(axis=0)


def factor_attribution(
    weights: pd.Series,
    betas: pd.DataFrame,
    factor_returns: pd.DataFrame,
    diagnostics: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Approximate annual factor-return contribution (exposure x factor premium).

    Premiums are sample means, which are very noisy over short windows: treat the output
    as descriptive, not predictive. If ``diagnostics`` is supplied, the weighted stock
    alphas are added as a separate, unexplained row.
    """
    exposure = portfolio_factor_exposure(weights, betas)
    annual_factor_premium = factor_returns[betas.columns].mean() * TRADING_DAYS
    result = pd.DataFrame({
        "Exposure": exposure,
        "Annual factor return": annual_factor_premium,
        "Estimated contribution": exposure * annual_factor_premium,
    })
    factor_total = result["Estimated contribution"].sum()
    result.loc["Total factor contribution"] = [np.nan, np.nan, factor_total]

    if diagnostics is not None and "Alpha (annualised, approx.)" in diagnostics:
        w = weights.reindex(diagnostics.index).fillna(0.0)
        alpha = float((w * diagnostics["Alpha (annualised, approx.)"]).sum())
        result.loc["Weighted alpha (unexplained)"] = [np.nan, np.nan, alpha]
        result.loc["Total (factors + alpha)"] = [np.nan, np.nan, factor_total + alpha]
    return result


# --------------------------------------------------------------------------- #
# Optimisation
# --------------------------------------------------------------------------- #
def _minimum_band_widening(A_ub, b_ub, n, max_weight) -> float | None:
    """Smallest uniform widening t of every exposure band that makes the problem feasible."""
    c = np.zeros(n + 1)
    c[-1] = 1.0
    A = np.hstack([A_ub, -np.ones((A_ub.shape[0], 1))])
    res = linprog(
        c=c,
        A_ub=A,
        b_ub=b_ub,
        A_eq=np.hstack([np.ones((1, n)), np.zeros((1, 1))]),
        b_eq=np.array([1.0]),
        bounds=[(0.0, max_weight)] * n + [(0.0, None)],
        method="highs",
    )
    return float(res.x[-1]) if res.success else None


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
    cov_shrinkage: float = 0.0,
    mu_shrinkage: float = 0.0,
) -> tuple[pd.Series, pd.Series, dict]:
    """Optimise long-only weights subject to factor-exposure bands.

    Steps: (1) an LP checks feasibility and, if infeasible, reports how much wider the
    bands must be; (2) SLSQP (with analytic gradients) minimises variance from the LP
    solution; (3) for 'Maximum Sharpe', SLSQP is re-run from the min-variance solution.

    ``cov_shrinkage`` (0-1) shrinks the covariance toward a scaled identity, and
    ``mu_shrinkage`` (0-1) shrinks expected returns toward their cross-sectional mean.
    Both default to 0 (historical sample estimates). Historical means are very noisy, so
    a non-zero ``mu_shrinkage`` is advisable for the Maximum Sharpe objective.
    """
    if mode not in {"neutral", "smart_beta"}:
        raise ValueError("mode must be 'neutral' or 'smart_beta'.")
    if objective not in {"Minimum volatility", "Maximum Sharpe"}:
        raise ValueError("objective must be 'Minimum volatility' or 'Maximum Sharpe'.")
    if not np.isfinite(max_weight) or not 0 < max_weight <= 1:
        raise ValueError("max_weight must be greater than 0 and no more than 1.")
    if not np.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be a finite annual rate.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite, non-negative number.")
    for name, val in (("cov_shrinkage", cov_shrinkage), ("mu_shrinkage", mu_shrinkage)):
        if not np.isfinite(val) or not 0 <= val <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("asset_returns must be a non-empty DataFrame.")
    if not isinstance(factor_returns, pd.DataFrame) or factor_returns.empty:
        raise ValueError("factor_returns must be a non-empty DataFrame.")
    if not isinstance(betas, pd.DataFrame) or betas.empty:
        raise ValueError("betas must be a non-empty DataFrame.")

    tickers = list(asset_returns.columns)
    n = len(tickers)
    if n < 2:
        raise ValueError("At least two assets are required.")
    if len(set(tickers)) != n:
        raise ValueError("asset_returns contains duplicate ticker columns.")
    if max_weight * n < 1.0 - 1e-9:
        raise ValueError(
            f"The {max_weight:.1%} maximum weight is infeasible for {n} assets. "
            f"Set max_weight to at least {1.0 / n:.1%}."
        )

    # Use only dates available in both datasets and remove invalid observations.
    common = asset_returns.index.intersection(factor_returns.index)
    if len(common) == 0:
        raise ValueError("No overlapping dates between asset returns and factor returns.")
    aligned_returns = asset_returns.loc[common, tickers].apply(pd.to_numeric, errors="coerce")
    aligned_returns = aligned_returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(aligned_returns) < 60:
        raise ValueError(
            f"Only {len(aligned_returns)} valid overlapping daily observations remain; "
            "at least 60 are required. Increase the lookback period or check missing price data."
        )

    mu = aligned_returns.mean().to_numpy(dtype=float) * TRADING_DAYS
    cov = aligned_returns.cov().to_numpy(dtype=float) * TRADING_DAYS
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Return or covariance estimates contain non-finite values.")

    cov = (cov + cov.T) / 2.0
    scale = max(float(np.trace(cov) / n), 1e-8)
    if cov_shrinkage > 0:
        cov = (1.0 - cov_shrinkage) * cov + cov_shrinkage * scale * np.eye(n)
    if mu_shrinkage > 0:
        mu = (1.0 - mu_shrinkage) * mu + mu_shrinkage * mu.mean()

    # Scale-aware ridge only if the matrix is (near-)singular, e.g. more assets than days.
    eig_min = float(np.linalg.eigvalsh(cov).min())
    if eig_min <= 1e-10:
        cov += np.eye(n) * (abs(eig_min) + scale * 1e-8 + 1e-10)

    betas_aligned = betas.reindex(index=tickers).apply(pd.to_numeric, errors="coerce")
    if betas_aligned.shape[1] == 0:
        raise ValueError("No factor columns were found in the beta estimates.")
    if betas_aligned.isna().any().any():
        missing = betas_aligned.index[betas_aligned.isna().any(axis=1)].tolist()
        raise ValueError(
            "Factor beta estimates are missing or non-numeric for: " + ", ".join(missing)
        )

    factor_names = list(betas_aligned.columns)
    B = betas_aligned.to_numpy(dtype=float)
    if not np.isfinite(B).all():
        raise ValueError("Factor beta estimates contain non-finite values.")

    if mode == "neutral":
        targets = {name: 0.0 for name in STYLE_FACTORS}
        targets["Market"] = 1.0
        if target_exposures:
            warnings.warn("target_exposures is ignored in 'neutral' mode.", stacklevel=2)
    else:
        targets = DEFAULT_TARGETS.copy()
        if target_exposures:
            unknown = set(target_exposures) - set(factor_names)
            if unknown:
                raise ValueError("Unknown target factor(s): " + ", ".join(sorted(unknown)))
            targets.update(target_exposures)

    target_vec = np.array([targets.get(name, 0.0) for name in factor_names], dtype=float)
    if not np.isfinite(target_vec).all():
        raise ValueError("Target factor exposures must all be finite numbers.")

    # The market band is never tighter than +/-0.10, even if `tolerance` is smaller,
    # because a near-exact market beta is rarely attainable with a small stock universe.
    tolerance_vec = np.full(len(factor_names), float(tolerance), dtype=float)
    if "Market" in factor_names:
        tolerance_vec[factor_names.index("Market")] = max(float(tolerance), 0.10)

    exposure_matrix = B.T  # (factors x assets)
    lower = target_vec - tolerance_vec
    upper = target_vec + tolerance_vec
    A_ub = np.vstack([exposure_matrix, -exposure_matrix])
    b_ub = np.concatenate([upper, -lower])
    bounds = [(0.0, max_weight)] * n
    A_eq, b_eq = np.ones((1, n)), np.array([1.0])

    feasible = linprog(
        c=np.zeros(n), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
        bounds=bounds, method="highs",
    )
    if not feasible.success:
        widen = _minimum_band_widening(A_ub, b_ub, n, max_weight)
        hint = (
            f" Widening every band by about {widen:.3f} (i.e. tolerance of roughly "
            f"{tolerance + widen:.3f}) would make it feasible."
            if widen is not None else ""
        )
        raise ValueError(
            "No portfolio can satisfy the selected factor exposure bands and stock-weight "
            f"limits ({feasible.message}).{hint} Otherwise raise max_weight or use a "
            "broader/more diversified stock universe."
        )

    if objective == "Maximum Sharpe":
        # Maximising a Sharpe ratio whose numerator is negative rewards *more* volatility,
        # so refuse when no feasible portfolio beats the risk-free rate.
        best = linprog(
            c=-mu, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
        )
        if best.success and -best.fun <= risk_free_rate:
            raise ValueError(
                f"No feasible portfolio has expected return above the risk-free rate "
                f"({-best.fun:.2%} <= {risk_free_rate:.2%}); Maximum Sharpe is not meaningful. "
                "Use 'Minimum volatility', or set mu_shrinkage > 0."
            )

    def variance(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def variance_grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * (cov @ w)

    def negative_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(max(variance(w), 1e-16))
        return -float((w @ mu - risk_free_rate) / vol)

    def negative_sharpe_grad(w: np.ndarray) -> np.ndarray:
        vol = np.sqrt(max(variance(w), 1e-16))
        excess = float(w @ mu - risk_free_rate)
        return -(mu / vol - excess * (cov @ w) / vol ** 3)

    constraints = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(n)},
        {"type": "ineq", "fun": lambda w: upper - exposure_matrix @ w,
         "jac": lambda w: -exposure_matrix},
        {"type": "ineq", "fun": lambda w: exposure_matrix @ w - lower,
         "jac": lambda w: exposure_matrix},
    ]

    def is_valid(w: np.ndarray) -> bool:
        w = np.asarray(w, dtype=float)
        if not np.isfinite(w).all():
            return False
        exp = exposure_matrix @ w
        return not (
            abs(float(w.sum()) - 1.0) > 1e-6
            or np.any(w < -1e-7)
            or np.any(w > max_weight + 1e-7)
            or np.any(exp < lower - 1e-5)
            or np.any(exp > upper + 1e-5)
        )

    def solve(fun, jac, x0):
        return minimize(
            fun, x0, jac=jac, method="SLSQP", bounds=bounds, constraints=constraints,
            options={"maxiter": 3000, "ftol": 1e-10, "disp": False},
        )

    result = solve(variance, variance_grad, feasible.x)
    if objective == "Maximum Sharpe":
        start = result.x if is_valid(result.x) else feasible.x
        result = solve(negative_sharpe, negative_sharpe_grad, start)

    # SLSQP sometimes reports failure (e.g. "positive directional derivative") while
    # sitting on a perfectly good point. Judge the answer by the constraints, not the flag.
    if not is_valid(result.x):
        raise RuntimeError(
            "Factor-constrained optimisation failed after a feasible starting point was found: "
            f"{result.message}. Try a wider exposure tolerance or a different objective."
        )
    if not result.success:
        warnings.warn(
            f"Optimiser reported '{result.message}' but returned a constraint-satisfying "
            "solution; it may not be exactly optimal.",
            stacklevel=2,
        )

    # No rounding/renormalisation of the raw solution (it could break the exposure bands).
    solution = np.asarray(result.x, dtype=float)
    weights = pd.Series(solution, index=tickers, name="Factor portfolio weight")
    weights[weights.abs() < 1e-10] = 0.0
    exposures = portfolio_factor_exposure(weights, betas_aligned)
    portfolio_return = float(solution @ mu)
    portfolio_volatility = float(np.sqrt(max(variance(solution), 0.0)))
    stats = {
        "Expected return": portfolio_return,
        "Volatility": portfolio_volatility,
        "Sharpe": (portfolio_return - risk_free_rate) / max(portfolio_volatility, 1e-12),
        "Mode": mode,
        "Objective": objective,
        "Targets": targets,
        "Tolerance": tolerance,
        "Optimiser message": str(result.message),
        "Solver converged": bool(result.success),
        "Observations": int(len(aligned_returns)),
        "Maximum weight": float(max_weight),
        "Covariance shrinkage": cov_shrinkage,
        "Return shrinkage": mu_shrinkage,
        "Factor constraints satisfied": True,
    }
    return weights, exposures, stats
