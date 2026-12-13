"""
EGARCH(1,1,1) volatility modelling utilities for the portfolio app.

Input returns must be decimal daily returns (e.g. 0.01 = 1%).
The arch package expects percentage returns here, so this module scales
returns by 100 internally and converts volatility estimates back to decimals.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd


def fit_egarch(
    returns: pd.Series,
    distribution: str = "t",
    forecast_horizon: int = 5,
    simulations: int = 1000,
    min_observations: int = 250,
) -> dict:
    """Fit a zero-mean EGARCH(1,1,1) model and return diagnostics/forecasts."""
    try:
        from arch import arch_model
    except ImportError as exc:
        raise ImportError(
            "The 'arch' package is required. Add 'arch>=7.2.0' to requirements.txt."
        ) from exc

    if distribution not in {"normal", "t"}:
        raise ValueError("distribution must be either 'normal' or 't'.")

    y = pd.to_numeric(returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(y) < min_observations:
        raise ValueError(
            f"Need at least {min_observations} valid daily observations; found {len(y)}."
        )

    # Scaling to percentage points improves numerical stability in arch.
    y_pct = y * 100.0
    model = arch_model(
        y_pct,
        mean="Zero",
        vol="EGARCH",
        p=1,
        o=1,
        q=1,
        dist=distribution,
        rescale=False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit(disp="off", show_warning=False)

    if getattr(fitted, "convergence_flag", 0) != 0:
        raise RuntimeError(
            f"EGARCH optimiser did not converge (code {fitted.convergence_flag})."
        )

    horizon = int(forecast_horizon)
    if not 1 <= horizon <= 20:
        raise ValueError("forecast_horizon must be between 1 and 20 days.")

    # EGARCH multi-step forecasts require simulation in arch.
    if horizon == 1:
        forecast = fitted.forecast(horizon=1, reindex=False)
    else:
        forecast = fitted.forecast(
            horizon=horizon,
            method="simulation",
            simulations=max(200, int(simulations)),
            reindex=False,
        )

    # Variance is in percentage-points squared. Convert to decimal volatility.
    variance_pct2 = forecast.variance.iloc[-1].to_numpy(dtype=float)
    forecast_daily_vol = np.sqrt(np.maximum(variance_pct2, 0.0)) / 100.0
    forecast_annual_vol = forecast_daily_vol * np.sqrt(252.0)

    conditional_daily_vol = pd.Series(
        np.asarray(fitted.conditional_volatility, dtype=float) / 100.0,
        index=y.index,
        name="Conditional daily volatility",
    )
    conditional_annual_vol = conditional_daily_vol * np.sqrt(252.0)
    conditional_annual_vol.name = "Conditional annualised volatility"

    params = fitted.params
    pvals = fitted.pvalues
    alpha = float(params.get("alpha[1]", np.nan))
    gamma = float(params.get("gamma[1]", np.nan))
    beta = float(params.get("beta[1]", np.nan))

    # In EGARCH, beta is the AR(1) coefficient of log-variance, so it IS the persistence.
    # Half-life = days for a log-variance shock to decay by 50%.
    if np.isfinite(beta) and 0 < beta < 1:
        half_life = float(np.log(0.5) / np.log(beta))
    elif np.isfinite(beta) and beta >= 1:
        half_life = np.inf          # non-stationary: shocks never decay
    else:
        half_life = np.nan          # beta <= 0: no meaningful persistence

    diagnostics = {
        "Observations": int(fitted.nobs),
        "Log likelihood": float(fitted.loglikelihood),
        "AIC": float(fitted.aic),
        "BIC": float(fitted.bic),
        "Omega": float(params.get("omega", np.nan)),
        "Alpha (shock magnitude)": alpha,
        "Alpha p-value": float(pvals.get("alpha[1]", np.nan)),
        "Gamma (asymmetry)": gamma,
        "Gamma p-value": float(pvals.get("gamma[1]", np.nan)),
        "Beta (persistence)": beta,
        "Beta p-value": float(pvals.get("beta[1]", np.nan)),
        "Half-life (days)": half_life,
        "Degrees of freedom": float(params.get("nu", np.nan)),
        "Last conditional annualised volatility": float(conditional_annual_vol.iloc[-1]),
        "Forecast annualised volatility": float(forecast_annual_vol[-1]),
    }

    return {
        "fit": fitted,
        "conditional_volatility": conditional_annual_vol,
        "forecast_daily_volatility": forecast_daily_vol,
        "forecast_annualised_volatility": forecast_annual_vol,
        "forecast_horizon": horizon,
        "diagnostics": diagnostics,
        "params": params,
        "alpha": alpha,
        "gamma": gamma,
        "beta": beta,
        "persistence": beta,
        "half_life": half_life,
        "distribution": distribution,
    }


def portfolio_return_series(
    asset_returns: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """
    Build a daily fixed-weight portfolio return series.

    This assumes the portfolio is rebalanced to the supplied weights each day.
    """
    common = [ticker for ticker in weights.index if ticker in asset_returns.columns]
    if not common:
        raise ValueError("No overlap between portfolio weights and return columns.")

    w = weights.reindex(common).astype(float)
    if not np.isfinite(w.to_numpy()).all() or w.sum() <= 0:
        raise ValueError("Portfolio weights must be finite and have a positive sum.")
    w = w / w.sum()

    aligned = asset_returns[common].replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if aligned.empty:
        raise ValueError("No complete daily return observations for the portfolio.")

    portfolio_returns = aligned.mul(w, axis=1).sum(axis=1)
    portfolio_returns.name = "Portfolio"
    return portfolio_returns


def egarch_results_table(results: dict[str, dict]) -> pd.DataFrame:
    """Fit statistics and forecasts only (parameters are in egarch_params_table)."""
    if not results:
        return pd.DataFrame()
    cols = ["Observations", "Log likelihood", "AIC", "BIC", "Degrees of freedom",
            "Last conditional annualised volatility", "Forecast annualised volatility"]
    full = pd.DataFrame({name: item["diagnostics"] for name, item in results.items()}).T
    return full[cols]


def egarch_params_table(results: dict[str, dict]) -> pd.DataFrame:
    """Alpha (shock size), gamma (asymmetry) and beta (persistence), each with its p-value."""
    if not results:
        return pd.DataFrame()
    cols = ["Alpha (shock magnitude)", "Alpha p-value",
            "Beta (persistence)", "Beta p-value", "Half-life (days)",
            "Gamma (asymmetry)", "Gamma p-value"]
    full = pd.DataFrame({name: item["diagnostics"] for name, item in results.items()}).T
    return full[cols]
