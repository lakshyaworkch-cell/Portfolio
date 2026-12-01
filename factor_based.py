"""Factor-based portfolio construction using Yahoo Finance ETF proxies.
"""Robust Fama-French factor analysis and factor-constrained portfolio construction.

This module provides:
- Flexible historical lookback (1-10 years, configurable by caller)
- Daily ETF-proxy factor returns
- OLS stock-level factor exposures and regression diagnostics
- Portfolio-level factor exposures and approximate factor attribution
- Long-only factor-neutral and smart-beta optimisation
Factor data are daily Fama-French returns expressed in decimal units. The RF
column is used to convert asset returns to excess returns and is never treated
as an explanatory factor. Five-factor model: Mkt-RF, SMB, HML, RMW, CMA.

Important: ETF spreads are investable proxies, not pure academic factor portfolios.
The optimiser uses Ledoit-Wolf covariance shrinkage, explicit feasibility
checks, bounded long-only weights, and post-solution constraint validation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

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
FF5_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
STYLE_FACTORS = ["SMB", "HML", "RMW", "CMA"]
DEFAULT_FF5_PATH = Path(__file__).parent / "data" / "F-F_Research_Data_5_Factors_2x3_daily.csv"


def _clean_daily_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name} must be a non-empty pandas DataFrame.")
    out = frame.copy()
    idx = pd.to_datetime(out.index, errors="coerce").tz_localize(None)
    if idx.isna().any():
        raise ValueError(f"{name} contains invalid dates in its index.")
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def load_fama_french_data(path: str | Path = DEFAULT_FF5_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the supplied Kenneth French daily FF5 CSV.

    Expected columns: Date, Mkt-RF, SMB, HML, RMW, CMA, RF. Source values are
    percentages (e.g. 0.25 means 0.25%), so they are divided by 100 exactly once.
    Returns (five factor return columns, daily risk-free return series).
    """
    path = Path(path)
    if not path.exists():
        fallback = Path(__file__).parent / "F-F_Research_Data_5_Factors_2x3_daily.csv"
        if fallback.exists():
            path = fallback
        else:
            raise FileNotFoundError(
                f"Fama-French data not found at {path}. Put the CSV in the app's data/ folder."
            )
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().replace("\ufeff", "") for c in raw.columns]
    required = ["Date", *FF5_COLUMNS, "RF"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Fama-French CSV is missing columns: {', '.join(missing)}")
    dates = pd.to_datetime(raw["Date"].astype(str).str.replace(r"\.0$", "", regex=True),
                           format="%Y%m%d", errors="coerce")
    if dates.isna().any():
        bad_count = int(dates.isna().sum())
        raise ValueError(f"Fama-French CSV contains {bad_count} invalid Date value(s).")
    data = raw[required[1:]].apply(pd.to_numeric, errors="coerce")
    if data.isna().any().any():
        raise ValueError("Fama-French CSV contains missing or non-numeric factor observations.")
    data.index = dates.dt.normalize()
    data = data[~data.index.duplicated(keep="last")].sort_index()
    if len(data) < 252:
        raise ValueError(f"Only {len(data)} daily observations in the Fama-French file; at least 252 are required.")
    if float(data.abs().stack().quantile(0.99)) > 25:
        raise ValueError("Factor values appear to be in an unexpected scale; expected percentage values.")
    data = data / 100.0
    factors = data[FF5_COLUMNS].copy()
    factors.attrs["source"] = str(path)
    factors.attrs["units"] = "decimal daily returns"
    return factors, data["RF"].rename("RF")


def prepare_excess_returns(
    asset_returns: pd.DataFrame, factor_returns: pd.DataFrame, risk_free: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Align daily stock returns, FF factors and RF; return excess stock returns."""
    assets = _clean_daily_frame(asset_returns, "asset_returns")
    factors = _clean_daily_frame(factor_returns, "factor_returns")
    rf = pd.to_numeric(risk_free.copy(), errors="coerce")
    rf.index = pd.to_datetime(rf.index, errors="coerce").tz_localize(None).normalize()
    rf = rf[~rf.index.duplicated(keep="last")].sort_index()
    if not set(FF5_COLUMNS).issubset(factors.columns):
        raise ValueError(f"factor_returns must contain: {', '.join(FF5_COLUMNS)}")
    common = assets.index.intersection(factors.index).intersection(rf.index)
    if len(common) == 0:
        raise ValueError("No overlapping dates between stock returns, Fama-French factors and RF.")
    assets = assets.loc[common]
    factors = factors.loc[common, FF5_COLUMNS]
    rf = rf.loc[common]
    joined = pd.concat([assets, factors, rf.rename("RF")], axis=1).dropna(how="any")
    if joined.empty:
        raise ValueError("All overlapping observations were removed due to missing data.")
    excess = joined[assets.columns].sub(joined["RF"], axis=0)
    return excess, joined[FF5_COLUMNS], joined["RF"]


def _download_close(tickers: list[str], years: int) -> pd.DataFrame:
    """Download auto-adjusted close prices with yfinance's varying column layouts."""
    if not isinstance(years, int) or not 1 <= years <= 10:
        raise ValueError("years must be an integer between 1 and 10.")

    tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    if not tickers:
        raise ValueError("At least one ticker is required.")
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
    raw = yf.download(tickers=tickers, period=f"{years}y", interval="1d", auto_adjust=True,
                      progress=False, threads=True, group_by="column")
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no price data. Try again later.")

    if isinstance(raw.columns, pd.MultiIndex):
        # Standard yfinance layout: (Price field, Ticker). Also handle reversed levels.
        if "Close" in raw.columns.get_level_values(0):
            prices = raw.xs("Close", axis=1, level=0)
        elif "Close" in raw.columns.get_level_values(1):
@@ -58,373 +123,251 @@ def _download_close(tickers: list[str], years: int) -> pd.DataFrame:
            raise ValueError("Yahoo Finance response did not contain Close prices.")
    else:
        if "Close" not in raw.columns:
            raise ValueError("Yahoo Finance response did not contain a Close column.")
            raise ValueError("Yahoo Finance response did not contain Close prices.")
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.reindex(columns=tickers)
    prices = prices.dropna(how="all").ffill()
        prices = prices.to_frame(name=tickers[0])
    prices.columns = [str(c).upper() for c in prices.columns]
    prices = prices.reindex(columns=tickers).dropna(how="all").sort_index()
    if prices.empty or prices.isna().all().any():
        missing = [t for t in tickers if t not in prices or prices[t].isna().all()]
        raise ValueError("No usable price history for: " + ", ".join(missing or tickers))
    # Do not forward-fill long suspensions/missing histories; returns use valid rows only.
    return prices


def fetch_asset_returns(tickers: list[str], years: int = 5) -> pd.DataFrame:
    """Fetch portfolio-stock daily simple returns for the requested lookback."""
    prices = _download_close(tickers, years)
    returns = prices.pct_change(fill_method=None)
    return returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    return _clean_daily_frame(returns, "asset returns").dropna(how="any")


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
    """Backward-compatible ETF proxy helper; not used by the FF5 Streamlit tab."""
    proxy_map = {"Market": ("SPY", None), "Size": ("IWM", "SPY"),
                 "Value": ("IWD", "IWF"), "Momentum": ("MTUM", "SPY"),
                 "Quality": ("QUAL", "SPY"), "Low Volatility": ("USMV", "SPY")}
    tickers = sorted({t for pair in proxy_map.values() for t in pair if t})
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
    rets = prices.pct_change(fill_method=None)
    out = pd.DataFrame(index=rets.index)
    for name, (long_t, short_t) in proxy_map.items():
        out[name] = rets[long_t] if short_t is None else rets[long_t] - rets[short_t]
    return out.replace([np.inf, -np.inf], np.nan).dropna(how="any")


def estimate_factor_exposures(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    min_observations: int = 60,
    asset_returns: pd.DataFrame, factor_returns: pd.DataFrame, min_observations: int = 252,
    hac_lags: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate OLS factor betas and HAC/Newey-West statistical diagnostics.
    """OLS factor betas with Newey-West HAC inference and fit diagnostics.

    Returns
    -------
    betas : DataFrame
        One row per asset and one column per factor.
    diagnostics : DataFrame
        Regression fit statistics plus each factor's HAC robust standard error,
        t-statistic, two-sided p-value, and 95% confidence interval.

    Each p-value tests H0: the corresponding factor beta equals zero. HAC
    standard errors allow for heteroskedasticity and autocorrelation in daily
    regression residuals; they do not eliminate model or proxy limitations.
    asset_returns must be excess returns when the regressors include Mkt-RF.
    """
    import statsmodels.api as sm

    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("asset_returns must be a non-empty DataFrame.")
    if not isinstance(factor_returns, pd.DataFrame) or factor_returns.empty:
        raise ValueError("factor_returns must be a non-empty DataFrame.")
    if not isinstance(min_observations, int) or min_observations < 1:
        raise ValueError("min_observations must be a positive integer.")

    common = asset_returns.index.intersection(factor_returns.index)
    assets = _clean_daily_frame(asset_returns, "asset_returns")
    factors = _clean_daily_frame(factor_returns, "factor_returns")
    if factors.columns.duplicated().any():
        raise ValueError("Duplicate factor columns are not allowed.")
    common = assets.index.intersection(factors.index)
    if len(common) == 0:
        raise ValueError("No overlapping dates between stock returns and factor returns.")

    ydf = asset_returns.loc[common].sort_index().apply(pd.to_numeric, errors="coerce")
    xdf = factor_returns.loc[common].sort_index().apply(pd.to_numeric, errors="coerce")
    if xdf.columns.duplicated().any():
        raise ValueError("factor_returns contains duplicate factor columns.")

    factor_names = list(xdf.columns)
    rows: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict] = {}

    for ticker in ydf.columns:
        regression_data = pd.concat(
            [ydf[ticker].rename("asset_return"), xdf], axis=1
        ).replace([np.inf, -np.inf], np.nan).dropna()
        n_obs = len(regression_data)
        required = max(min_observations, (len(factor_names) + 1) * 5)
        if n_obs < required:
            raise ValueError(
                f"Only {n_obs} valid overlapping observations for {ticker}; "
                f"at least {required} are required. Try a longer lookback."
            )

        y = regression_data["asset_return"]
        X = sm.add_constant(regression_data[factor_names], has_constant="add")
        if np.linalg.matrix_rank(X.to_numpy(dtype=float)) < X.shape[1]:
            raise ValueError(
                f"The factor regression for {ticker} is rank-deficient. "
                "One or more factor proxies may be redundant or highly collinear."
            )

        # Newey-West lag rule of thumb for daily observations.
        hac_lags = max(1, int(np.floor(4 * (n_obs / 100.0) ** (2.0 / 9.0))))
        hac_lags = min(hac_lags, n_obs - 1)
        fitted_model = sm.OLS(y, X).fit(
            cov_type="HAC", cov_kwds={"maxlags": hac_lags}
        )

        coef = fitted_model.params
        rows[ticker] = coef.reindex(factor_names).to_numpy(dtype=float)
        diag = {
            "Alpha (daily)": float(coef["const"]),
            "Alpha (annualised, approx.)": float(coef["const"] * TRADING_DAYS),
            "Alpha HAC SE": float(fitted_model.bse["const"]),
            "Alpha t-stat": float(fitted_model.tvalues["const"]),
            "Alpha p-value": float(fitted_model.pvalues["const"]),
            "R-squared": float(fitted_model.rsquared),
            "Adjusted R-squared": float(fitted_model.rsquared_adj),
            "Observations": int(fitted_model.nobs),
            "Regression rank": int(np.linalg.matrix_rank(X.to_numpy(dtype=float))),
            "HAC max lags": int(hac_lags),
        raise ValueError("No overlapping dates between asset returns and factors.")
    assets, factors = assets.loc[common], factors.loc[common]
    if len(factors.columns) == 0 or factors.shape[1] > 8:
        raise ValueError("Use between 1 and 8 explanatory factors.")
    betas, diagnostics = {}, {}
    for ticker in assets.columns:
        reg = pd.concat([assets[ticker].rename("y"), factors], axis=1).dropna()
        n = len(reg)
        required = max(int(min_observations), (factors.shape[1] + 1) * 20)
        if n < required:
            raise ValueError(f"{ticker}: only {n} valid observations; at least {required} are required.")
        X = sm.add_constant(reg[factors.columns], has_constant="add")
        rank = int(np.linalg.matrix_rank(X.to_numpy(dtype=float)))
        if rank < X.shape[1]:
            raise ValueError(f"{ticker}: factor design matrix is rank deficient; check factor collinearity.")
        if hac_lags is None:
            nlags = min(n - 1, max(1, int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))))
        else:
            if not isinstance(hac_lags, int) or not 0 <= hac_lags < n:
                raise ValueError("hac_lags must be an integer between 0 and observations - 1.")
            nlags = hac_lags
        fit = sm.OLS(reg["y"], X, missing="raise").fit(cov_type="HAC", cov_kwds={"maxlags": nlags})
        betas[ticker] = fit.params.reindex(factors.columns).astype(float)
        ci = fit.conf_int(alpha=0.05)
        row = {
            "Alpha (daily)": float(fit.params["const"]),
            "Alpha (annualised, arithmetic)": float(fit.params["const"] * TRADING_DAYS),
            "Alpha HAC SE": float(fit.bse["const"]),
            "Alpha t-stat": float(fit.tvalues["const"]),
            "Alpha p-value": float(fit.pvalues["const"]),
            "R-squared": float(fit.rsquared), "Adjusted R-squared": float(fit.rsquared_adj),
            "Observations": int(fit.nobs), "Regression rank": rank, "HAC max lags": nlags,
            "Residual volatility (annualised)": float(fit.resid.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        }
        confidence_intervals = fitted_model.conf_int(alpha=0.05)
        for factor in factor_names:
            diag[f"{factor} HAC SE"] = float(fitted_model.bse[factor])
            diag[f"{factor} t-stat"] = float(fitted_model.tvalues[factor])
            diag[f"{factor} p-value"] = float(fitted_model.pvalues[factor])
            diag[f"{factor} 95% CI lower"] = float(confidence_intervals.loc[factor, 0])
            diag[f"{factor} 95% CI upper"] = float(confidence_intervals.loc[factor, 1])
        diagnostics[ticker] = diag

    betas = pd.DataFrame.from_dict(rows, orient="index", columns=factor_names)
    diagnostic_df = pd.DataFrame.from_dict(diagnostics, orient="index")
    return betas, diagnostic_df
        for factor in factors.columns:
            row[f"{factor} HAC SE"] = float(fit.bse[factor])
            row[f"{factor} t-stat"] = float(fit.tvalues[factor])
            row[f"{factor} p-value"] = float(fit.pvalues[factor])
            row[f"{factor} 95% CI lower"] = float(ci.loc[factor, 0])
            row[f"{factor} 95% CI upper"] = float(ci.loc[factor, 1])
        diagnostics[ticker] = row
    return pd.DataFrame.from_dict(betas, orient="index"), pd.DataFrame.from_dict(diagnostics, orient="index")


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
    w = pd.to_numeric(weights, errors="coerce")
    b = betas.apply(pd.to_numeric, errors="coerce")
    if w.isna().any() or b.isna().any().any():
        raise ValueError("Weights and factor betas must be numeric and finite.")
    if not np.isfinite(w.to_numpy()).all() or not np.isfinite(b.to_numpy()).all():
        raise ValueError("Weights and factor betas must be finite.")
    aligned = w.reindex(b.index).fillna(0.0)
    return b.mul(aligned, axis=0).sum(axis=0)


def factor_attribution(weights: pd.Series, betas: pd.DataFrame, factor_returns: pd.DataFrame) -> pd.DataFrame:
    """Approximate arithmetic annual factor contribution; not a full return attribution."""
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
    premiums = factor_returns.mean() * TRADING_DAYS
    result = pd.DataFrame({"Exposure": exposure, "Annual factor return": premiums,
                           "Estimated contribution": exposure * premiums})
    result.loc["Total factor contribution"] = [np.nan, np.nan, result["Estimated contribution"].sum()]
    return result


def _annual_covariance(returns: pd.DataFrame, method: str = "ledoit_wolf") -> np.ndarray:
    x = returns.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Returns contain non-finite observations.")
    if method == "ledoit_wolf":
        try:
            from sklearn.covariance import LedoitWolf
            cov_daily = LedoitWolf().fit(x).covariance_
        except ImportError as exc:
            raise ImportError("Install scikit-learn to use Ledoit-Wolf covariance shrinkage.") from exc
    elif method == "sample":
        cov_daily = np.cov(x, rowvar=False, ddof=1)
    else:
        raise ValueError("covariance_method must be 'ledoit_wolf' or 'sample'.")
    cov = np.asarray(cov_daily, dtype=float) * TRADING_DAYS
    cov = (cov + cov.T) / 2.0
    eig_min = float(np.linalg.eigvalsh(cov).min())
    if eig_min < -1e-8:
        raise ValueError("Estimated covariance matrix is not positive semidefinite.")
    if eig_min <= 1e-10:
        scale = max(float(np.trace(cov) / cov.shape[0]), 1e-8)
        cov += np.eye(cov.shape[0]) * (abs(eig_min) + scale * 1e-8 + 1e-10)
    return cov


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
    asset_returns: pd.DataFrame, factor_returns: pd.DataFrame, betas: pd.DataFrame,
    mode: str = "neutral", max_weight: float = 0.30, risk_free_rate: float = 0.04,
    target_exposures: dict[str, float] | None = None, tolerance: float = 0.15,
    objective: str = "Minimum volatility", covariance_method: str = "ledoit_wolf",
    min_observations: int = 252,
) -> tuple[pd.Series, pd.Series, dict]:
    """Optimise long-only weights subject to factor-exposure bands.

    The function first solves a linear feasibility problem. Its feasible solution
    is then used as the starting point for SLSQP, avoiding failures caused by an
    equal-weight starting portfolio that violates the exposure constraints.
    """
    """Optimise long-only portfolio weights under factor exposure constraints."""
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
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("asset_returns must be a non-empty DataFrame.")
    if not isinstance(factor_returns, pd.DataFrame) or factor_returns.empty:
        raise ValueError("factor_returns must be a non-empty DataFrame.")
    if not isinstance(betas, pd.DataFrame) or betas.empty:
        raise ValueError("betas must be a non-empty DataFrame.")

        raise ValueError("Unsupported optimisation objective.")
    if not (np.isfinite(max_weight) and 0 < max_weight <= 1):
        raise ValueError("max_weight must be in (0, 1].")
    if max_weight * asset_returns.shape[1] < 1 - 1e-10:
        raise ValueError(f"Max weight {max_weight:.1%} is infeasible for {asset_returns.shape[1]} assets.")
    if not np.isfinite(risk_free_rate) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Risk-free rate and tolerance must be finite; tolerance cannot be negative.")
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty or asset_returns.shape[1] < 2:
        raise ValueError("Provide at least two assets in asset_returns.")
    tickers = list(asset_returns.columns)
    if len(tickers) < 2:
        raise ValueError("At least two assets are required.")
    if len(set(tickers)) != len(tickers):
        raise ValueError("asset_returns contains duplicate ticker columns.")
    if max_weight * len(tickers) < 1.0 - 1e-9:
        minimum_cap = 1.0 / len(tickers)
        raise ValueError(
            f"The {max_weight:.1%} maximum weight is infeasible for {len(tickers)} assets. "
            f"Set max_weight to at least {minimum_cap:.1%}."
        )

    # Use only dates available in both datasets and remove invalid observations.
        raise ValueError("Duplicate asset tickers are not allowed.")
    common = asset_returns.index.intersection(factor_returns.index)
    if len(common) == 0:
        raise ValueError("No overlapping dates between asset returns and factor returns.")
    aligned_returns = asset_returns.loc[common, tickers].copy()
    aligned_returns = aligned_returns.apply(pd.to_numeric, errors="coerce")
    aligned_returns = aligned_returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(aligned_returns) < 60:
        raise ValueError(
            f"Only {len(aligned_returns)} valid overlapping daily observations remain; "
            "at least 60 are required. Increase the lookback period or check missing price data."
        )

    mu = aligned_returns.mean().to_numpy(dtype=float) * TRADING_DAYS
    cov = aligned_returns.cov().to_numpy(dtype=float) * TRADING_DAYS
    aligned = asset_returns.loc[common, tickers].apply(pd.to_numeric, errors="coerce")
    aligned = aligned.replace([np.inf, -np.inf], np.nan).dropna(how="any").sort_index()
    if len(aligned) < min_observations:
        raise ValueError(f"Only {len(aligned)} common daily observations; at least {min_observations} are required.")
    if aligned.std().le(1e-10).any():
        bad = aligned.columns[aligned.std().le(1e-10)].tolist()
        raise ValueError("Near-constant asset return series: " + ", ".join(bad))
    mu = aligned.mean().to_numpy(dtype=float) * TRADING_DAYS
    cov = _annual_covariance(aligned, covariance_method)
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Return or covariance estimates contain non-finite values.")

    # Symmetrise and add scale-aware ridge regularisation for numerical stability.
    cov = (cov + cov.T) / 2.0
    eig_min = float(np.linalg.eigvalsh(cov).min())
    scale = max(float(np.trace(cov) / len(tickers)), 1e-8)
    if eig_min <= 1e-10:
        cov += np.eye(len(tickers)) * (abs(eig_min) + scale * 1e-8 + 1e-10)

    betas_aligned = betas.reindex(index=tickers).apply(pd.to_numeric, errors="coerce")
    if betas_aligned.isna().any().any():
        missing = betas_aligned.index[betas_aligned.isna().any(axis=1)].tolist()
        raise ValueError(
            "Factor beta estimates are missing or non-numeric for: " + ", ".join(missing)
        )
    if betas_aligned.shape[1] == 0:
        raise ValueError("No factor columns were found in the beta estimates.")

    factor_names = list(betas_aligned.columns)
    B = betas_aligned.to_numpy(dtype=float)
    if not np.isfinite(B).all():
        raise ValueError("Factor beta estimates contain non-finite values.")

    defaults = {
        "Market": 1.0,
        "Size": 0.15,
        "Value": 0.15,
        "Momentum": 0.20,
        "Quality": 0.20,
        "Low Volatility": 0.15,
    }
        raise ValueError("Expected returns or covariance matrix contains non-finite values.")
    b = betas.reindex(index=tickers).apply(pd.to_numeric, errors="coerce")
    if b.isna().any().any() or not np.isfinite(b.to_numpy(dtype=float)).all():
        raise ValueError("Missing or invalid factor betas for one or more assets.")
    factor_names = list(b.columns)
    if not factor_names:
        raise ValueError("No factor beta columns supplied.")
    defaults = {"Mkt-RF": 1.0, "SMB": 0.0, "HML": 0.0, "RMW": 0.0, "CMA": 0.0}
    if mode == "neutral":
        targets = {name: 0.0 for name in STYLE_FACTORS}
        targets["Market"] = 1.0
    else:
        targets = defaults.copy()
        if target_exposures:
            unknown = set(target_exposures) - set(factor_names)
            if unknown:
                raise ValueError(
                    "Unknown target factor(s): " + ", ".join(sorted(unknown))
                )
            targets.update(target_exposures)

    target_vec = np.array([targets.get(name, 0.0) for name in factor_names], dtype=float)
    if not np.isfinite(target_vec).all():
        raise ValueError("Target factor exposures must all be finite numbers.")

    tolerance_vec = np.full(len(factor_names), float(tolerance), dtype=float)
    if "Market" in factor_names:
        tolerance_vec[factor_names.index("Market")] = max(float(tolerance), 0.10)

    # Convert lower/upper exposure bands into linear inequalities for linprog.
    # B.T @ w <= upper and -(B.T @ w) <= -lower.
    exposure_matrix = B.T
    lower = target_vec - tolerance_vec
    upper = target_vec + tolerance_vec
    else:
        targets = {"Mkt-RF": 1.0, "SMB": 0.15, "HML": 0.15, "RMW": 0.15, "CMA": 0.15}
    if target_exposures:
        unknown = set(target_exposures) - set(factor_names)
        if unknown:
            raise ValueError("Unknown target factor(s): " + ", ".join(sorted(unknown)))
        targets.update(target_exposures)
    target_vec = np.array([targets.get(f, 0.0) for f in factor_names], dtype=float)
    tol_vec = np.full(len(factor_names), float(tolerance))
    if "Mkt-RF" in factor_names:
        tol_vec[factor_names.index("Mkt-RF")] = max(float(tolerance), 0.10)
    lower, upper = target_vec - tol_vec, target_vec + tol_vec
    exposure_matrix = b.to_numpy(dtype=float).T
    A_ub = np.vstack([exposure_matrix, -exposure_matrix])
    b_ub = np.concatenate([upper, -lower])

    feasible = linprog(
        c=np.zeros(len(tickers)),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=np.ones((1, len(tickers))),
        b_eq=np.array([1.0]),
        bounds=[(0.0, max_weight)] * len(tickers),
        method="highs",
    )
    b_ub = np.r_[upper, -lower]
    feasible = linprog(np.zeros(len(tickers)), A_ub=A_ub, b_ub=b_ub,
                       A_eq=np.ones((1, len(tickers))), b_eq=np.array([1.0]),
                       bounds=[(0.0, max_weight)] * len(tickers), method="highs")
    if not feasible.success:
        raise ValueError(
            "No portfolio can satisfy the selected factor exposure bands and stock-weight "
            f"limits ({feasible.message}). Increase the exposure tolerance, raise max_weight, "
            "or select a broader/more diversified stock universe."
        )

    def variance(weights: np.ndarray) -> float:
        return float(weights @ cov @ weights)
        raise ValueError("Exposure targets are infeasible with the current stock universe and weight cap. "
                         f"Solver: {feasible.message}. Widen tolerance, raise max weight or add assets.")

    def negative_sharpe(weights: np.ndarray) -> float:
        volatility = np.sqrt(max(variance(weights), 1e-16))
        return -float((weights @ mu - risk_free_rate) / volatility)
    def variance(w: np.ndarray) -> float:
        return float(w @ cov @ w)
    def objective_fn(w: np.ndarray) -> float:
        vol = np.sqrt(max(variance(w), 1e-16))
        if objective == "Minimum volatility":
            return variance(w)
        return -float((w @ mu - risk_free_rate) / vol)

    objective_fn = variance if objective == "Minimum volatility" else negative_sharpe
    constraints = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": lambda w: upper - exposure_matrix @ w},
        {"type": "ineq", "fun": lambda w: exposure_matrix @ w - lower},
    ]

    result = minimize(
        objective_fn,
        feasible.x,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * len(tickers),
        constraints=constraints,
        options={"maxiter": 3000, "ftol": 1e-10, "disp": False},
    )
    if not result.success:
        raise RuntimeError(
            "Factor-constrained optimisation failed after a feasible starting point was found: "
            + str(result.message)
            + ". Try a wider exposure tolerance or a different objective."
        )

    # Do not silently round or renormalise weights: either operation can break
    # the exposure constraints. Validate the optimiser's raw solution instead.
    starts = [feasible.x, np.repeat(1.0 / len(tickers), len(tickers))]
    candidates = []
    for start in starts:
        if np.any(start > max_weight + 1e-9):
            continue
        res = minimize(objective_fn, start, method="SLSQP", bounds=[(0.0, max_weight)] * len(tickers),
                       constraints=constraints, options={"maxiter": 3000, "ftol": 1e-11, "disp": False})
        if res.success and np.isfinite(res.fun):
            candidates.append(res)
    if not candidates:
        raise RuntimeError("SLSQP could not find a valid optimum from the feasible starting point.")
    result = min(candidates, key=lambda r: r.fun)
    solution = np.asarray(result.x, dtype=float)
    actual_exposures = exposure_matrix @ solution
    if (
        not np.isfinite(solution).all()
        or abs(float(solution.sum()) - 1.0) > 1e-6
        or np.any(solution < -1e-7)
        or np.any(solution > max_weight + 1e-7)
        or np.any(actual_exposures < lower - 1e-6)
        or np.any(actual_exposures > upper + 1e-6)
    ):
        raise RuntimeError("The optimiser returned weights that violate portfolio constraints.")

    exposures_array = exposure_matrix @ solution
    if (not np.isfinite(solution).all() or abs(solution.sum() - 1.0) > 1e-6
        or np.any(solution < -1e-7) or np.any(solution > max_weight + 1e-7)
        or np.any(exposures_array < lower - 1e-6) or np.any(exposures_array > upper + 1e-6)):
        raise RuntimeError("Optimiser returned a solution that violates portfolio constraints.")
    weights = pd.Series(solution, index=tickers, name="Factor portfolio weight")
    weights[weights.abs() < 1e-10] = 0.0
    exposures = portfolio_factor_exposure(weights, betas_aligned)
    portfolio_return = float(solution @ mu)
    portfolio_volatility = float(np.sqrt(max(variance(solution), 0.0)))
    exposures = portfolio_factor_exposure(weights, b)
    vol = float(np.sqrt(max(variance(solution), 0.0)))
    ret = float(solution @ mu)
    stats = {
        "Expected return": portfolio_return,
        "Volatility": portfolio_volatility,
        "Sharpe": (portfolio_return - risk_free_rate) / max(portfolio_volatility, 1e-12),
        "Mode": mode,
        "Objective": objective,
        "Targets": targets,
        "Tolerance": tolerance,
        "Optimiser message": str(result.message),
        "Observations": int(len(aligned_returns)),
        "Maximum weight": float(max_weight),
        "Factor constraints satisfied": True,
        "Expected return": ret, "Volatility": vol,
        "Sharpe": float((ret - risk_free_rate) / max(vol, 1e-12)),
        "Mode": mode, "Objective": objective, "Targets": targets,
        "Tolerance": float(tolerance), "Observations": int(len(aligned)),
        "Maximum weight": float(max_weight), "Covariance estimator": covariance_method,
        "Factor constraints satisfied": True, "Optimiser message": str(result.message),
    }
    return weights, exposures, stats
