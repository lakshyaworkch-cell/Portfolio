"""EGARCH helper used by app.py. Requires the optional `arch` package."""
from __future__ import annotations
import numpy as np
import pandas as pd


def portfolio_return_series(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    aligned = asset_returns.reindex(columns=weights.index).dropna()
    w = weights.reindex(aligned.columns).astype(float)
    if aligned.empty or not np.isclose(w.sum(), 1.0):
        raise ValueError("Need aligned returns and weights summing to one.")
    return aligned.mul(w, axis=1).sum(axis=1).rename("Portfolio")


def fit_egarch(returns: pd.Series, distribution="t", forecast_horizon=10, simulations=1000):
    """Fit EGARCH(1,1,1); input daily decimal returns, output annualised volatility."""
    try:
        from arch import arch_model
    except ImportError as exc:
        raise ImportError("Install the 'arch' package: pip install arch") from exc
    y = pd.to_numeric(returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(y) < 250:
        raise ValueError("At least 250 daily observations are recommended for EGARCH.")
    if distribution not in {"t", "normal"}:
        raise ValueError("distribution must be 't' or 'normal'.")
    model = arch_model(y * 100.0, mean="Constant", vol="EGARCH", p=1, o=1, q=1,
                       dist=distribution, rescale=False)
    result = model.fit(disp="off", show_warning=False)
    forecast = result.forecast(horizon=int(forecast_horizon), method="simulation",
                               simulations=int(simulations), reindex=False)
    variance = forecast.variance.iloc[-1].to_numpy(dtype=float)
    forecast_ann = np.sqrt(np.maximum(variance, 0)) / 100.0 * np.sqrt(252)
    conditional = pd.Series(np.asarray(result.conditional_volatility)/100.0*np.sqrt(252),
                            index=y.index, name="Conditional annualised volatility")
    params = result.params
    return {
        "conditional_volatility": conditional,
        "forecast_annualised_volatility": forecast_ann,
        "omega": float(params.get("omega", np.nan)),
        "alpha": float(params.get("alpha[1]", np.nan)),
        "gamma": float(params.get("gamma[1]", np.nan)),
        "beta": float(params.get("beta[1]", np.nan)),
        "degrees_of_freedom": float(params.get("nu", np.nan)),
        "log_likelihood": float(result.loglikelihood),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "convergence_flag": int(result.convergence_flag),
    }


def egarch_results_table(results):
    rows = {}
    for name, r in results.items():
        rows[name] = {k: r.get(k, np.nan) for k in [
            "omega", "alpha", "gamma", "beta", "degrees_of_freedom",
            "log_likelihood", "aic", "bic", "convergence_flag"]}
        rows[name]["Last conditional annualised volatility"] = float(r["conditional_volatility"].iloc[-1])
        rows[name]["Forecast annualised volatility"] = float(r["forecast_annualised_volatility"][-1])
    return pd.DataFrame.from_dict(rows, orient="index")
