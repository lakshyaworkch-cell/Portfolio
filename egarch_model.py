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


# --------------------------------------------------------------------------- #
# EGARCH-filtered simulation (used by the CVaR and Monte Carlo tabs)
# --------------------------------------------------------------------------- #
# ln(sigma^2) is clipped to this range (percent-squared units) so a long simulation can't
# overflow: sigma stays between 0.02% and 100% per day.
_LN_MIN, _LN_MAX = np.log(4e-4), np.log(1e4)


def fit_egarch_state(
    returns: pd.Series,
    distribution: str = "t",
    min_observations: int = 200,
) -> dict:
    """Fit EGARCH(1,1,1) and return everything needed to roll the model forward.

    Unlike fit_egarch (diagnostics + arch forecasts) this returns plain floats and arrays, so it
    can be cached, and it exposes the parameters and standardised residuals that
    EGARCHSimulator and egarch_risk_forecast need.

    The recursion constant c in  alpha * (|z| - c)  is read back from the fitted series and the
    recursion is checked against arch's own conditional volatilities, so a change in arch's
    parameterisation raises an error instead of silently giving wrong numbers.
    """
    try:
        from arch import arch_model
    except ImportError as exc:
        raise ImportError("The 'arch' package is required. Add 'arch>=7.2.0' to requirements.txt.") from exc
    if distribution not in {"normal", "t"}:
        raise ValueError("distribution must be either 'normal' or 't'.")

    y = pd.to_numeric(returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(y) < min_observations:
        raise ValueError(f"Need at least {min_observations} valid daily observations; found {len(y)}.")

    y_pct = y * 100.0
    model = arch_model(y_pct, mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist=distribution, rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit(disp="off", show_warning=False)
    if getattr(fitted, "convergence_flag", 0) != 0:
        raise RuntimeError(f"EGARCH optimiser did not converge (code {fitted.convergence_flag}).")

    p = fitted.params
    omega, alpha = float(p["omega"]), float(p["alpha[1]"])
    gamma, beta = float(p["gamma[1]"]), float(p["beta[1]"])
    cond_vol = np.asarray(fitted.conditional_volatility, dtype=float)      # percent
    z = np.asarray(fitted.std_resid, dtype=float)
    ln = np.log(cond_vol ** 2)

    # ln s2_t - (omega + alpha|z_{t-1}| + gamma z_{t-1} + beta ln s2_{t-1}) is the constant -alpha*c
    e = ln[1:] - (omega + alpha * np.abs(z[:-1]) + gamma * z[:-1] + beta * ln[:-1])
    if float(np.std(e)) > 1e-4:
        raise RuntimeError("EGARCH recursion could not be reproduced from arch's output; "
                           "the installed arch version may use a different parameterisation.")
    c = float(-np.mean(e) / alpha) if abs(alpha) > 1e-8 else float(np.sqrt(2.0 / np.pi))

    ln_next = omega + alpha * (abs(z[-1]) - c) + gamma * z[-1] + beta * ln[-1]
    return {
        "omega": omega, "alpha": alpha, "gamma": gamma, "beta": beta, "c": c,
        "nu": float(p.get("nu", np.nan)),
        "std_resid": z, "index": y.index,
        "ln_next": float(ln_next),                  # ln of next day's variance (percent^2)
        "last_cond_vol_annual": float(cond_vol[-1] / 100.0 * np.sqrt(252.0)),
        "next_vol_annual": float(np.exp(0.5 * ln_next) / 100.0 * np.sqrt(252.0)),
        "sample_vol_annual": float(y.std(ddof=1) * np.sqrt(252.0)),
        "distribution": distribution, "nobs": int(len(y)),
    }


class EGARCHSimulator:
    """Filtered historical simulation for several assets at once.

    Each asset has its own fitted EGARCH volatility process. Shocks are drawn by resampling
    whole days of standardised residuals (all assets from the same date), which keeps the
    cross-asset dependence and the fat tails of the data. Starting from today's conditional
    volatility, each path then evolves with its own volatility clustering.
    """

    def __init__(self, states: dict[str, dict], demean: bool = True):
        if not states:
            raise ValueError("No fitted EGARCH states supplied.")
        self.tickers = list(states)
        zs = pd.DataFrame({t: pd.Series(s["std_resid"], index=s["index"]) for t, s in states.items()}).dropna()
        if len(zs) < 100:
            raise ValueError("Fewer than 100 common standardised residuals; need more overlapping history.")
        Z = zs.to_numpy(dtype=float)
        # Zero-mean shocks so the drift is whatever the caller passes in, not a by-product of the fit.
        self.Z = Z - Z.mean(axis=0) if demean else Z
        arr = lambda k: np.array([states[t][k] for t in self.tickers], dtype=float)
        self.omega, self.alpha, self.gamma = arr("omega"), arr("alpha"), arr("gamma")
        self.beta, self.c, self.ln_next = arr("beta"), arr("c"), arr("ln_next")

    def simulate(self, sims: int, horizon: int, rng=None, seed: int | None = None,
                 drift=None, paths: bool = False) -> np.ndarray:
        """Simulated simple returns.

        paths=False: (sims, n_assets) array of returns summed over the horizon.
        paths=True : (sims, horizon, n_assets) array of daily returns.
        drift is a per-asset daily mean return added to every day (default 0).
        """
        rng = np.random.default_rng(seed) if rng is None else rng
        n, T = len(self.tickers), len(self.Z)
        drift = np.zeros(n) if drift is None else np.asarray(drift, dtype=float)
        ln = np.tile(self.ln_next, (sims, 1))
        out = np.empty((sims, horizon, n)) if paths else np.zeros((sims, n))
        for t in range(horizon):
            z = self.Z[rng.integers(0, T, size=sims)]
            r = np.maximum(drift + np.exp(0.5 * ln) / 100.0 * z, -0.99)
            if paths:
                out[:, t, :] = r
            else:
                out += r
            ln = np.clip(self.omega + self.alpha * (np.abs(z) - self.c) + self.gamma * z + self.beta * ln,
                         _LN_MIN, _LN_MAX)
        return out


def egarch_risk_forecast(
    returns: np.ndarray | pd.Series,
    confidence: float = 0.95,
    window: int = 250,
    refit_every: int = 20,
    distribution: str = "t",
) -> pd.DataFrame:
    """Rolling one-day-ahead VaR / CVaR from an EGARCH model, with no look-ahead.

    The model is re-estimated on the trailing `window` returns every `refit_every` days. In between,
    the parameters stay fixed while the conditional variance is updated each day with the
    realised return. VaR and CVaR are the conditional volatility times the empirical quantile and
    tail mean of the window's standardised residuals (filtered historical simulation).

    Returns a frame with columns var, cvar, sigma (all positive, as return-losses / daily vol).
    """
    r = np.asarray(returns, dtype=float)
    n_test = len(r) - window
    if n_test <= 0:
        raise ValueError("Not enough returns for the chosen window.")
    if window < 150:
        raise ValueError("EGARCH needs an estimation window of at least 150 days.")

    var, cvar, sigma = np.empty(n_test), np.empty(n_test), np.empty(n_test)
    state, ln, mvar, mcvar = None, None, None, None
    for k in range(n_test):
        t = window + k
        if k % refit_every == 0:
            try:
                new = fit_egarch_state(pd.Series(r[t - window:t]), distribution, min_observations=150)
                z = new["std_resid"]
                q = np.quantile(z, 1.0 - confidence)
                state, ln = new, new["ln_next"]
                mvar, mcvar = -q, -float(z[z <= q].mean())
            except Exception:
                if state is None:
                    raise                      # the very first fit must work
        s = np.exp(0.5 * ln) / 100.0           # today's conditional daily volatility (decimal)
        var[k], cvar[k], sigma[k] = s * mvar, s * mcvar, s
        z_obs = r[t] / s                       # then learn today's return and roll the variance on
        ln = float(np.clip(state["omega"] + state["alpha"] * (abs(z_obs) - state["c"])
                           + state["gamma"] * z_obs + state["beta"] * ln, _LN_MIN, _LN_MAX))
    return pd.DataFrame({"var": var, "cvar": cvar, "sigma": sigma})


def fit_states(returns_df: pd.DataFrame, distribution: str = "t") -> tuple[dict, dict]:
    """Fit EGARCH(1,1,1) for every column. Returns (states, failures) so one bad stock doesn't kill the rest."""
    states, failures = {}, {}
    for t in returns_df.columns:
        try:
            states[t] = fit_egarch_state(returns_df[t], distribution)
        except Exception as e:
            failures[t] = str(e)
    return states, failures


_cached_fit_states = None


def cached_fit_states(returns_df: pd.DataFrame, distribution: str = "t") -> tuple[dict, dict]:
    """fit_states wrapped in st.cache_data. One shared cache for every tab that needs EGARCH fits."""
    global _cached_fit_states
    if _cached_fit_states is None:
        import streamlit as st
        _cached_fit_states = st.cache_data(show_spinner="Fitting an EGARCH model for each stock...",
                                           ttl=3600)(fit_states)
    return _cached_fit_states(returns_df, distribution)
