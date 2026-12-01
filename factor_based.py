"""Fama-French 5-factor regression and factor-constrained portfolio construction."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

TRADING_DAYS = 252
FF5_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
STYLE_FACTORS = ["SMB", "HML", "RMW", "CMA"]
DEFAULT_FF5_PATH = Path(__file__).parent / "data" / "F-F_Research_Data_5_Factors_2x3_daily.csv"


def _clean_daily_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name} must be a non-empty DataFrame.")
    out = frame.copy()
    idx = pd.to_datetime(out.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    if idx.isna().any():
        raise ValueError(f"{name} has invalid dates.")
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out


def load_fama_french_data(path: str | Path = DEFAULT_FF5_PATH):
    """Read Kenneth French daily FF5 CSV; source values are percentages, converted once."""
    path = Path(path)
    if not path.exists():
        alternatives = [
            Path(__file__).parent / "data" / "F-F_Research_Data_5_Factors_2x3_daily.csv",
            Path(__file__).parent / "F-F_Research_Data_5_Factors_2x3_daily.csv",
        ]
        path = next((p for p in alternatives if p.exists()), path)
    if not path.exists():
        raise FileNotFoundError(f"Fama-French daily CSV not found: {path}")
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().replace("\ufeff", "") for c in raw.columns]
    required = ["Date", *FF5_COLUMNS, "RF"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))
    dates = pd.to_datetime(raw["Date"].astype(str).str.replace(r"\.0$", "", regex=True),
                           format="%Y%m%d", errors="coerce")
    data = raw[required[1:]].apply(pd.to_numeric, errors="coerce")
    valid = dates.notna() & data.notna().all(axis=1)
    data = data.loc[valid].copy()
    data.index = dates.loc[valid].dt.normalize()
    data = data[~data.index.duplicated(keep="last")].sort_index() / 100.0
    if len(data) < 60:
        raise ValueError(f"Only {len(data)} valid daily factor observations found.")
    if data.abs().stack().quantile(.99) > .25:
        raise ValueError("Factor values appear not to be percentage returns as expected.")
    factors = data[FF5_COLUMNS].copy()
    factors.attrs["source"] = str(path)
    return factors, data["RF"].rename("RF")


def prepare_excess_returns(asset_returns, factor_returns, risk_free):
    assets = _clean_daily_frame(asset_returns, "asset_returns")
    factors = _clean_daily_frame(factor_returns, "factor_returns")
    rf = pd.to_numeric(risk_free.copy(), errors="coerce")
    idx = pd.to_datetime(rf.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    rf.index = idx.normalize()
    rf = rf[~rf.index.duplicated(keep="last")].sort_index()
    if not set(FF5_COLUMNS).issubset(factors.columns):
        raise ValueError("factor_returns must contain all five FF5 columns.")
    common = assets.index.intersection(factors.index).intersection(rf.index)
    if common.empty:
        raise ValueError("No overlapping dates across asset returns, factors and RF.")
    joined = pd.concat([assets.loc[common], factors.loc[common, FF5_COLUMNS],
                        rf.loc[common].rename("RF")], axis=1).dropna()
    if joined.empty:
        raise ValueError("No complete observations after aligning the data.")
    excess = joined[assets.columns].sub(joined["RF"], axis=0)
    return excess, joined[FF5_COLUMNS], joined["RF"]


def _download_close(tickers, years=5):
    import yfinance as yf
    tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    if not tickers:
        raise ValueError("Enter at least one ticker.")
    raw = yf.download(tickers=tickers, period=f"{int(years)}y", interval="1d",
                      auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no price data.")
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw.xs("Close", axis=1, level=0)
        elif "Close" in raw.columns.get_level_values(1):
            prices = raw.xs("Close", axis=1, level=1)
        else:
            raise ValueError("Close prices are missing from Yahoo Finance response.")
    else:
        if "Close" not in raw:
            raise ValueError("Close prices are missing from Yahoo Finance response.")
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices.columns = [str(c).upper() for c in prices.columns]
    prices = prices.reindex(columns=tickers).dropna(how="all").sort_index()
    missing = [t for t in tickers if t not in prices or prices[t].notna().sum() < 60]
    if missing:
        raise ValueError("Insufficient price history for: " + ", ".join(missing))
    return prices


def fetch_asset_returns(tickers, years=5):
    prices = _download_close(tickers, years)
    return _clean_daily_frame(prices.pct_change(fill_method=None), "asset_returns").dropna(how="any")


def estimate_factor_exposures(asset_returns, factor_returns, min_observations=120, hac_lags=None):
    """OLS factor betas with Newey-West HAC standard errors, p-values and confidence intervals."""
    import statsmodels.api as sm
    assets = _clean_daily_frame(asset_returns, "asset_returns")
    factors = _clean_daily_frame(factor_returns, "factor_returns")
    common = assets.index.intersection(factors.index)
    if common.empty:
        raise ValueError("No overlapping dates for regression.")
    assets, factors = assets.loc[common], factors.loc[common]
    betas, diagnostics = {}, {}
    for ticker in assets:
        reg = pd.concat([assets[ticker].rename("y"), factors], axis=1).dropna()
        n = len(reg)
        required = max(int(min_observations), (factors.shape[1] + 1) * 20)
        if n < required:
            raise ValueError(f"{ticker}: {n} observations; at least {required} required.")
        X = sm.add_constant(reg[factors.columns], has_constant="add")
        if np.linalg.matrix_rank(X.to_numpy(float)) < X.shape[1]:
            raise ValueError(f"{ticker}: factor design matrix is rank deficient.")
        lags = (min(n - 1, max(1, int(np.floor(4 * (n / 100) ** (2 / 9)))))
                if hac_lags is None else int(hac_lags))
        if not 0 <= lags < n:
            raise ValueError("hac_lags must be between zero and observations minus one.")
        fit = sm.OLS(reg["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        ci = fit.conf_int()
        betas[ticker] = fit.params.reindex(factors.columns).astype(float)
        row = {
            "Alpha (daily)": float(fit.params["const"]),
            "Alpha (annualised, arithmetic)": float(fit.params["const"] * TRADING_DAYS),
            "Alpha HAC SE": float(fit.bse["const"]),
            "Alpha t-stat": float(fit.tvalues["const"]),
            "Alpha p-value": float(fit.pvalues["const"]),
            "R-squared": float(fit.rsquared),
            "Adjusted R-squared": float(fit.rsquared_adj),
            "Observations": int(fit.nobs),
            "HAC max lags": int(lags),
            "Residual volatility (annualised)": float(fit.resid.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        }
        for factor in factors.columns:
            row[f"{factor} HAC SE"] = float(fit.bse[factor])
            row[f"{factor} t-stat"] = float(fit.tvalues[factor])
            row[f"{factor} p-value"] = float(fit.pvalues[factor])
            row[f"{factor} 95% CI lower"] = float(ci.loc[factor, 0])
            row[f"{factor} 95% CI upper"] = float(ci.loc[factor, 1])
        diagnostics[ticker] = row
    return pd.DataFrame.from_dict(betas, orient="index"), pd.DataFrame.from_dict(diagnostics, orient="index")


def portfolio_factor_exposure(weights, betas):
    w = pd.to_numeric(weights, errors="coerce")
    b = betas.apply(pd.to_numeric, errors="coerce")
    if w.isna().any() or b.isna().any().any():
        raise ValueError("Weights and betas must be numeric.")
    return b.mul(w.reindex(b.index).fillna(0), axis=0).sum(axis=0)


def factor_attribution(weights, betas, factor_returns):
    exposure = portfolio_factor_exposure(weights, betas)
    premiums = factor_returns.mean() * TRADING_DAYS
    result = pd.DataFrame({"Exposure": exposure, "Annual factor return": premiums,
                           "Estimated contribution": exposure * premiums})
    result.loc["Total factor contribution"] = [np.nan, np.nan, result["Estimated contribution"].sum()]
    return result


def _annual_covariance(returns, method="ledoit_wolf"):
    x = returns.to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Returns contain non-finite values.")
    if method == "ledoit_wolf":
        try:
            from sklearn.covariance import LedoitWolf
            daily = LedoitWolf().fit(x).covariance_
        except ImportError:
            daily = np.cov(x, rowvar=False, ddof=1)
    elif method == "sample":
        daily = np.cov(x, rowvar=False, ddof=1)
    else:
        raise ValueError("covariance_method must be 'ledoit_wolf' or 'sample'.")
    cov = np.atleast_2d(daily) * TRADING_DAYS
    cov = (cov + cov.T) / 2
    eig_min = np.linalg.eigvalsh(cov).min()
    if eig_min <= 1e-10:
        cov += np.eye(cov.shape[0]) * (abs(eig_min) + 1e-9)
    return cov


def construct_factor_portfolio(
    asset_returns, factor_returns, betas, mode="neutral", max_weight=.30,
    risk_free_rate=.04, target_exposures=None, tolerance=.15,
    objective="Minimum volatility", covariance_method="ledoit_wolf",
    min_observations=120, cvar_confidence=.95
):
    """Long-only factor-constrained optimiser. Objectives: min vol, max Sharpe, min CVaR."""
    if mode not in {"neutral", "smart_beta"}:
        raise ValueError("mode must be 'neutral' or 'smart_beta'.")
    if objective not in {"Minimum volatility", "Maximum Sharpe", "Minimum CVaR"}:
        raise ValueError("Unsupported objective.")
    if not 0 < max_weight <= 1 or max_weight * asset_returns.shape[1] < 1 - 1e-9:
        raise ValueError("The maximum weight is infeasible for this asset universe.")
    if not 0 < cvar_confidence < 1:
        raise ValueError("CVaR confidence must be between zero and one.")
    tickers = list(asset_returns.columns)
    common = asset_returns.index.intersection(factor_returns.index)
    aligned = asset_returns.loc[common, tickers].apply(pd.to_numeric, errors="coerce")
    aligned = aligned.replace([np.inf, -np.inf], np.nan).dropna()
    if len(aligned) < min_observations:
        raise ValueError(f"Only {len(aligned)} aligned observations; need {min_observations}.")
    mu = aligned.mean().to_numpy(float) * TRADING_DAYS
    cov = _annual_covariance(aligned, covariance_method)
    b = betas.reindex(tickers).apply(pd.to_numeric, errors="coerce")
    if b.isna().any().any():
        raise ValueError("Missing factor betas for one or more selected stocks.")
    names = list(b.columns)
    defaults = ({"Mkt-RF": 1., "SMB": 0., "HML": 0., "RMW": 0., "CMA": 0.}
                if mode == "neutral" else
                {"Mkt-RF": 1., "SMB": .15, "HML": .15, "RMW": .15, "CMA": .15})
    if target_exposures:
        defaults.update(target_exposures)
    target = np.array([defaults.get(f, 0.) for f in names])
    tol = np.full(len(names), float(tolerance))
    if "Mkt-RF" in names:
        tol[names.index("Mkt-RF")] = max(tol[names.index("Mkt-RF")], .10)
    B = b.to_numpy(float).T
    bounds = [(0., max_weight)] * len(tickers)
    A_ub = np.vstack([B, -B])
    b_ub = np.r_[target + tol, -(target - tol)]
    feasible = linprog(np.zeros(len(tickers)), A_ub=A_ub, b_ub=b_ub,
                       A_eq=np.ones((1, len(tickers))), b_eq=[1.],
                       bounds=bounds, method="highs")
    if not feasible.success:
        raise ValueError("Factor exposure targets are infeasible. Increase tolerance, weight cap, or universe.")

    if objective == "Minimum CVaR":
        # Loss scenarios are negative portfolio returns. Rockafellar-Uryasev LP.
        scenarios = aligned.to_numpy(float)
        losses = -scenarios
        n_obs, n_assets = losses.shape
        c = np.r_[np.zeros(n_assets), 1., np.full(n_obs, 1. / ((1-cvar_confidence)*n_obs))]
        A_scenario = np.hstack([losses, -np.ones((n_obs, 1)), -np.eye(n_obs)])
        b_scenario = np.zeros(n_obs)
        A_all = np.vstack([np.hstack([A_ub, np.zeros((A_ub.shape[0], 1+n_obs))]),
                           np.hstack([A_scenario, np.zeros((n_obs, 0))])])
        b_all = np.r_[b_ub, b_scenario]
        A_eq = np.zeros((1, n_assets+1+n_obs)); A_eq[0, :n_assets] = 1
        lp = linprog(c, A_ub=A_all, b_ub=b_all, A_eq=A_eq, b_eq=[1.],
                     bounds=bounds + [(None, None)] + [(0, None)]*n_obs, method="highs")
        if not lp.success:
            raise RuntimeError(f"CVaR optimisation failed: {lp.message}")
        w = lp.x[:n_assets]
        achieved_cvar = float(lp.fun)
    else:
        def objective_fn(w):
            variance = max(float(w @ cov @ w), 1e-16)
            if objective == "Minimum volatility":
                return variance
            return -float((w @ mu - risk_free_rate) / np.sqrt(variance))
        constraints = [
            {"type": "eq", "fun": lambda w: w.sum()-1},
            {"type": "ineq", "fun": lambda w: target+tol-B@w},
            {"type": "ineq", "fun": lambda w: B@w-(target-tol)},
        ]
        res = minimize(objective_fn, feasible.x, method="SLSQP", bounds=bounds,
                       constraints=constraints, options={"maxiter": 2500, "ftol": 1e-10})
        if not res.success:
            raise RuntimeError(f"Portfolio optimisation failed: {res.message}")
        w = res.x
        achieved_cvar = np.nan
    if abs(w.sum()-1) > 1e-5 or (w < -1e-6).any() or (w > max_weight+1e-6).any():
        raise RuntimeError("Optimiser returned weights outside constraints.")
    weights = pd.Series(w, index=tickers, name="Factor portfolio weight")
    exposures = portfolio_factor_exposure(weights, b)
    vol = float(np.sqrt(max(w @ cov @ w, 0)))
    ret = float(w @ mu)
    portfolio_returns = aligned.to_numpy(float) @ w
    tail = np.sort(portfolio_returns)[:max(1, int(np.ceil((1-cvar_confidence)*len(portfolio_returns))))]
    historical_cvar = float(-tail.mean())
    stats = {
        "Expected return": ret, "Volatility": vol,
        "Sharpe": (ret-risk_free_rate)/vol if vol else np.nan,
        "Historical CVaR": historical_cvar,
        "Optimised CVaR objective": achieved_cvar,
        "Mode": mode, "Objective": objective, "Targets": defaults,
        "Tolerance": float(tolerance), "Observations": int(len(aligned)),
        "Maximum weight": float(max_weight), "Covariance estimator": covariance_method,
        "Factor constraints satisfied": True,
    }
    return weights, exposures, stats
