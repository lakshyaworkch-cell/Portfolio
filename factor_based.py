"""Streamlit portfolio analytics app: MPT, historical CVaR, FF5 and EGARCH."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252
ROOT = Path(__file__).resolve().parent
DEFAULT_PORTFOLIO = ROOT / "data" / "portfolio.csv"
FF5_PATH = ROOT / "data" / "F-F_Research_Data_5_Factors_2x3_daily.csv"


def load_portfolio(path=DEFAULT_PORTFOLIO):
    df = pd.read_csv(path)
    required = {"ticker", "shares", "purchase_price", "current_price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"portfolio.csv missing columns: {', '.join(sorted(missing))}")
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    for c in ["shares", "purchase_price", "current_price"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if df["ticker"].duplicated().any():
        raise ValueError("portfolio.csv contains duplicate tickers.")
    if (df[["shares", "purchase_price", "current_price"]] < 0).any().any():
        raise ValueError("Shares and prices cannot be negative.")
    if df.empty or (df["shares"] * df["current_price"]).sum() <= 0:
        raise ValueError("Portfolio is empty or has zero market value.")
    df["company"] = df.get("company", df["ticker"])
    df["market_value"] = df["shares"] * df["current_price"]
    df["cost_basis"] = df["shares"] * df["purchase_price"]
    df["gain"] = df["market_value"] - df["cost_basis"]
    df["gain_pct"] = np.divide(df["gain"], df["cost_basis"],
                               out=np.zeros(len(df)), where=df["cost_basis"].to_numpy()!=0)
    df["weight"] = df["market_value"] / df["market_value"].sum()
    return df.set_index("ticker")


def fetch_prices(tickers, years=5):
    import yfinance as yf
    tickers = list(dict.fromkeys(tickers))
    raw = yf.download(tickers=tickers, period=f"{int(years)}y", interval="1d",
                      auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw.xs("Close", axis=1, level=0)
        else:
            prices = raw.xs("Close", axis=1, level=1)
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices.columns = [str(c).upper() for c in prices.columns]
    prices = prices.reindex(columns=tickers).dropna(how="all").sort_index()
    missing = [t for t in tickers if t not in prices or prices[t].notna().sum() < 60]
    if missing:
        raise ValueError("No usable price history for: " + ", ".join(missing))
    return prices


def prices_to_returns(prices, tickers=None):
    p = prices if tickers is None else prices.reindex(columns=list(tickers))
    return p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna(how="any")


def annual_stats(returns):
    return returns.mean()*TRADING_DAYS, returns.cov()*TRADING_DAYS


def portfolio_perf(w, mu, cov, rf):
    ret = float(np.asarray(w) @ mu.to_numpy())
    vol = float(np.sqrt(max(np.asarray(w) @ cov.to_numpy() @ np.asarray(w), 0)))
    return ret, vol, (ret-rf)/vol if vol > 0 else np.nan


def _optimise(fn, n, max_weight, x0=None):
    if max_weight*n < 1-1e-9:
        raise ValueError(f"Max weight {max_weight:.1%} is infeasible for {n} assets.")
    res = minimize(fn, np.repeat(1/n, n) if x0 is None else x0, method="SLSQP",
                   bounds=[(0, max_weight)]*n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}],
                   options={"maxiter": 1500, "ftol": 1e-11})
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def min_variance(mu, cov, max_weight=1.):
    return _optimise(lambda w: float(w @ cov.to_numpy() @ w), len(mu), max_weight)


def max_sharpe(mu, cov, rf, max_weight=1.):
    return _optimise(lambda w: -portfolio_perf(w, mu, cov, rf)[2], len(mu), max_weight)


def efficient_frontier(mu, cov, max_weight=1., points=35):
    wmin = min_variance(mu, cov, max_weight)
    low = float(wmin @ mu.to_numpy())
    high = float(mu.max())
    rows = []
    for target in np.linspace(low, high, points):
        cons = [{"type": "eq", "fun": lambda w: w.sum()-1},
                {"type": "eq", "fun": lambda w, t=target: w @ mu.to_numpy()-t}]
        res = minimize(lambda w: float(w @ cov.to_numpy() @ w), wmin,
                       method="SLSQP", bounds=[(0, max_weight)]*len(mu),
                       constraints=cons, options={"maxiter": 1000, "ftol": 1e-9})
        if res.success:
            rows.append({"Return": target, "Volatility": np.sqrt(res.x @ cov.to_numpy() @ res.x)})
    return pd.DataFrame(rows)


def historical_cvar_analysis(returns, values, confidence=.95):
    """Historical CVaR in currency units; component CVaR sums to portfolio CVaR."""
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")
    tickers = list(values.index)
    r = returns.reindex(columns=tickers).dropna()
    x = values.reindex(tickers).astype(float)
    if r.empty or x.isna().any() or x.sum() <= 0:
        raise ValueError("Insufficient aligned returns or invalid position values.")
    pnl = r.mul(x, axis=1)
    portfolio_pnl = pnl.sum(axis=1)
    cutoff = portfolio_pnl.quantile(1-confidence)
    tail = pnl.loc[portfolio_pnl <= cutoff]
    cvar_loss = float(-tail.sum(axis=1).mean())
    components = -tail.mean(axis=0)
    # Tail component contributions add exactly to historical portfolio CVaR.
    table = pd.DataFrame({
        "Position value": x,
        "Portfolio weight": x/x.sum(),
        "Component CVaR": components,
        "CVaR contribution (%)": components/cvar_loss if cvar_loss else 0.,
        "Standalone CVaR": -pnl.apply(lambda s: s.quantile(1-confidence)),
    })
    table["Marginal CVaR per $1,000"] = table["Component CVaR"] / x * 1000
    without = {}
    for ticker in tickers:
        remaining = [t for t in tickers if t != ticker]
        if not remaining:
            without[ticker] = 0.
        else:
            p = pnl[remaining].sum(axis=1)
            without[ticker] = float(-p[p <= p.quantile(1-confidence)].mean())
    table["Incremental CVaR"] = cvar_loss - pd.Series(without)
    return {"portfolio_cvar": cvar_loss, "table": table,
            "tail_observations": len(tail), "cutoff_pnl": float(cutoff),
            "standalone_sum": float(table["Standalone CVaR"].sum())}


def run_mpt(returns, holdings, rf=.04, max_weight=.30):
    tickers = list(holdings.index)
    r = returns.reindex(columns=tickers).dropna()
    mu, cov = annual_stats(r)
    current = holdings["weight"].reindex(tickers).to_numpy()
    wmin = min_variance(mu, cov, max_weight)
    wmax = max_sharpe(mu, cov, rf, max_weight)
    summary = pd.DataFrame(
        [portfolio_perf(current, mu, cov, rf), portfolio_perf(wmin, mu, cov, rf),
         portfolio_perf(wmax, mu, cov, rf)],
        index=["Current portfolio", "Minimum variance", "Maximum Sharpe"],
        columns=["Annual return", "Annual volatility", "Sharpe ratio"])
    weights = pd.DataFrame({"Current": current, "Minimum variance": wmin, "Maximum Sharpe": wmax},
                           index=tickers)
    frontier = efficient_frontier(mu, cov, max_weight)
    return {"returns": r, "mu": mu, "cov": cov, "summary": summary,
            "weights": weights, "frontier": frontier}


def _render_factor_tab(st, returns, weights, years, rf, max_weight):
    from factor_based import (load_fama_french_data, prepare_excess_returns,
        estimate_factor_exposures, portfolio_factor_exposure, factor_attribution,
        construct_factor_portfolio, FF5_COLUMNS)
    st.subheader("Fama–French five-factor model")
    st.caption("Daily asset returns are converted to excess returns using the daily RF series. Regressions use HAC/Newey–West inference.")
    ff_path = st.text_input("Fama–French daily CSV path", str(FF5_PATH), key="ff_path")
    min_obs = st.number_input("Minimum regression observations", 60, 2000, 120, 20)
    if st.button("Run factor regressions", type="primary", key="run_ff"):
        try:
            with st.spinner("Loading factors and estimating regressions..."):
                factors, rf_daily = load_fama_french_data(ff_path)
                excess, aligned_factors, _ = prepare_excess_returns(returns, factors, rf_daily)
                betas, diagnostics = estimate_factor_exposures(excess, aligned_factors,
                                                                 min_observations=int(min_obs))
                st.session_state["ff_betas"] = betas
                st.session_state["ff_diagnostics"] = diagnostics
                st.session_state["ff_factors"] = aligned_factors
                st.session_state["ff_excess"] = excess
                st.success(f"Regression completed for {len(betas)} assets.")
        except Exception as exc:
            st.error(f"Factor regression failed: {exc}")
    betas = st.session_state.get("ff_betas")
    diagnostics = st.session_state.get("ff_diagnostics")
    factors = st.session_state.get("ff_factors")
    if betas is None or diagnostics is None:
        st.info("Click **Run factor regressions** to estimate exposures and HAC p-values.")
        return
    st.markdown("#### Stock-level factor exposures (regression betas)")

    # Combine each company's beta with the HAC inference for that exact coefficient.
    # Keep one row per company so every factor's beta, p-value and significance
    # can be inspected side by side.
    exposure_display = betas.copy()
    for factor in betas.columns:
        p_col = f"{factor} p-value"
        if p_col not in diagnostics.columns:
            st.error(f"Missing {p_col} in regression diagnostics.")
            st.stop()

        p_values = diagnostics[p_col].reindex(betas.index)
        exposure_display[f"{factor} p-value"] = p_values
        exposure_display[f"{factor} significance"] = p_values.map(
            lambda p: (
                "1% level" if pd.notna(p) and p < 0.01 else
                "5% level" if pd.notna(p) and p < 0.05 else
                "10% level" if pd.notna(p) and p < 0.10 else
                "Not significant" if pd.notna(p) else
                "Unavailable"
            )
        )

    # Include the intercept separately: alpha is not a factor beta, but its
    # HAC p-value is still useful as a regression diagnostic.
    if "Alpha p-value" in diagnostics.columns:
        exposure_display["Alpha p-value"] = diagnostics["Alpha p-value"].reindex(betas.index)

    st.dataframe(
        exposure_display.style.format({
            col: "{:.4f}" for col in exposure_display.columns
            if col.endswith("p-value") or col in betas.columns
        }),
        use_container_width=True,
    )
    st.caption(
        "P-values test H0: the corresponding regression coefficient equals zero. "
        "Inference uses Newey-West HAC standard errors. Significance labels use "
        "unadjusted thresholds of 1%, 5%, and 10%; they are not multiple-testing adjusted."
    )

    with st.expander("Full regression diagnostics (HAC standard errors, t-statistics and confidence intervals)"):
        diagnostic_columns = [
            c for c in diagnostics.columns
            if c == "Alpha p-value"
            or c.endswith(("HAC SE", "t-stat", "p-value", "95% CI lower", "95% CI upper"))
        ]
        st.dataframe(diagnostics[diagnostic_columns], use_container_width=True)

    aligned_weights = weights.reindex(betas.index).fillna(0)
    if aligned_weights.sum() > 0:
        aligned_weights = aligned_weights/aligned_weights.sum()
        exposure = portfolio_factor_exposure(aligned_weights, betas)
        st.markdown("#### Current portfolio factor exposures")
        st.dataframe(exposure.rename("Portfolio exposure").to_frame().style.format("{:.4f}"),
                     use_container_width=True)
        st.markdown("#### Approximate factor attribution")
        st.dataframe(factor_attribution(aligned_weights, betas, factors).style.format("{:.4f}"),
                     use_container_width=True)
    st.markdown("#### Factor-constrained portfolio construction")
    mode = st.selectbox("Construction style", ["neutral", "smart_beta"])
    objective = st.selectbox("Optimisation objective",
                             ["Minimum volatility", "Maximum Sharpe", "Minimum CVaR"])
    tol = st.slider("Factor exposure tolerance", .05, .50, .15, .01)
    if st.button("Optimise factor portfolio", key="factor_optimise"):
        try:
            excess = st.session_state["ff_excess"]
            common = excess.index.intersection(factors.index)
            aligned_asset_returns = returns.loc[common].dropna()
            # Factor beta model is estimated on excess returns; optimiser covariance uses total returns.
            factor_weights, exposures, stats = construct_factor_portfolio(
                aligned_asset_returns, factors.loc[aligned_asset_returns.index], betas,
                mode=mode, max_weight=max_weight, risk_free_rate=rf,
                tolerance=tol, objective=objective, min_observations=int(min_obs))
            st.session_state["factor_opt_result"] = (factor_weights, exposures, stats)
        except Exception as exc:
            st.error(f"Factor portfolio optimisation failed: {exc}")
    result = st.session_state.get("factor_opt_result")
    if result:
        fw, fe, fs = result
        st.dataframe(fw.rename("Weight").to_frame().style.format("{:.2%}"), use_container_width=True)
        st.dataframe(fe.rename("Exposure").to_frame().style.format("{:.4f}"), use_container_width=True)
        st.json(fs)


def run_streamlit():
    import streamlit as st
    st.set_page_config(page_title="Portfolio Risk & Quant Analytics", layout="wide")
    st.title("Portfolio Risk & Quantitative Analytics")
    st.caption("MPT • Historical CVaR • Fama–French 5-factor regression • Factor optimisation • EGARCH")
    with st.sidebar:
        st.header("Model settings")
        years = st.slider("Price history (years)", 1, 10, 5)
        rf = st.number_input("Annual risk-free rate", 0., .20, .04, .005, format="%.3f")
        max_weight = st.slider("Maximum weight per asset", .10, 1., .30, .05)
        confidence = st.select_slider("CVaR confidence", options=[.90, .95, .975, .99], value=.95)
    st.info("Required files: data/portfolio.csv and data/F-F_Research_Data_5_Factors_2x3_daily.csv. The EGARCH tab also requires the `arch` package.")
    if not DEFAULT_PORTFOLIO.exists():
        st.error(f"Portfolio file not found: {DEFAULT_PORTFOLIO}")
        st.stop()
    try:
        original = load_portfolio()
    except Exception as exc:
        st.error(f"Cannot load portfolio: {exc}")
        st.stop()
    tickers = list(original.index)
    st.subheader("Portfolio holdings")
    st.dataframe(original[["company", "shares", "purchase_price", "current_price",
                           "market_value", "gain_pct", "weight"]].style.format({
        "purchase_price":"${:,.2f}", "current_price":"${:,.2f}",
        "market_value":"${:,.2f}", "gain_pct":"{:.2%}", "weight":"{:.2%}"}),
        use_container_width=True)
    try:
        with st.spinner("Downloading adjusted daily prices..."):
            prices = fetch_prices(tickers, years)
            returns = prices_to_returns(prices, tickers)
    except Exception as exc:
        st.error(f"Price download failed: {exc}")
        st.stop()
    if len(returns) < 60:
        st.error("At least 60 common daily return observations are required.")
        st.stop()
    latest_prices = prices.ffill().iloc[-1]
    current_values = original["shares"] * latest_prices.reindex(tickers)
    live_weights = current_values/current_values.sum()
    holdings = original.copy()
    holdings["current_price"] = latest_prices
    holdings["market_value"] = current_values
    holdings["weight"] = live_weights
    st.caption(f"Using {len(returns)} daily observations from {returns.index[0].date()} to {returns.index[-1].date()}. Prices are adjusted close.")
    try:
        result = run_mpt(returns, holdings, rf, max_weight)
    except Exception as exc:
        st.error(f"MPT calculation failed: {exc}")
        st.stop()
    st.subheader("Portfolio risk and return")
    st.dataframe(result["summary"].style.format({
        "Annual return":"{:.2%}", "Annual volatility":"{:.2%}", "Sharpe ratio":"{:.3f}"}),
        use_container_width=True)
    st.markdown("#### Portfolio weights")
    st.dataframe(result["weights"].style.format("{:.2%}"), use_container_width=True)
    tabs = st.tabs(["MPT & Efficient Frontier", "CVaR Risk Decomposition", "Fama–French & Factor Portfolios", "EGARCH"])
    with tabs[0]:
        st.subheader("Efficient frontier")
        if not result["frontier"].empty:
            st.scatter_chart(result["frontier"], x="Volatility", y="Return")
        st.markdown("#### Correlation matrix")
        st.dataframe(returns.corr().style.format("{:.2f}"), use_container_width=True)
    with tabs[1]:
        st.subheader(f"Historical CVaR decomposition ({confidence:.1%})")
        values = holdings["market_value"]
        try:
            cvar = historical_cvar_analysis(returns, values, confidence)
            m1, m2, m3 = st.columns(3)
            m1.metric("Portfolio CVaR", f"${cvar['portfolio_cvar']:,.2f}")
            m2.metric("Tail observations", str(cvar["tail_observations"]))
            m3.metric("Tail threshold P&L", f"${cvar['cutoff_pnl']:,.2f}")
            st.caption("CVaR is reported as a positive loss amount. Component CVaR contributions sum to portfolio CVaR (up to rounding).")
            st.dataframe(cvar["table"].style.format({
                "Position value":"${:,.2f}", "Portfolio weight":"{:.2%}",
                "Component CVaR":"${:,.2f}", "CVaR contribution (%)":"{:.2%}",
                "Standalone CVaR":"${:,.2f}", "Marginal CVaR per $1,000":"${:,.4f}",
                "Incremental CVaR":"${:,.2f}"}), use_container_width=True)
            st.bar_chart(cvar["table"]["Component CVaR"])
        except Exception as exc:
            st.error(f"CVaR calculation failed: {exc}")
    with tabs[2]:
        _render_factor_tab(st, returns, live_weights, years, rf, max_weight)
    with tabs[3]:
        st.subheader("EGARCH(1,1,1) conditional volatility")
        st.caption("Fits an EGARCH model to daily portfolio returns. Install `arch` to enable estimation.")
        if st.button("Estimate portfolio EGARCH", key="fit_egarch"):
            try:
                from egarch_model import fit_egarch
                series = returns.mul(live_weights, axis=1).sum(axis=1)
                fitted = fit_egarch(series, distribution="t", forecast_horizon=10, simulations=1000)
                st.session_state["egarch_fit"] = fitted
            except Exception as exc:
                st.error(f"EGARCH estimation failed: {exc}")
        fitted = st.session_state.get("egarch_fit")
        if fitted:
            st.json({k:v for k,v in fitted.items() if k not in {"conditional_volatility", "forecast_annualised_volatility"}})
            st.line_chart(fitted["conditional_volatility"])
            st.line_chart(pd.Series(fitted["forecast_annualised_volatility"], name="Forecast annualised volatility"))
        else:
            st.info("Click the button to estimate EGARCH after installing the requirements.")


def main():
    run_streamlit()


if __name__ == "__main__":
    main()
