"""Stress testing for the portfolio app.

Three tools:
1. Historical crash replay: what the portfolio's current holdings would have done in past crashes
   (stocks without history in a window are proxied by beta x S&P 500 return).
2. Hypothetical shocks (tech crash, interest-rate shocks, stagflation...): a 3-factor model
   (S&P 500, Nasdaq-minus-S&P "tech spread", change in the 10y yield) estimated from daily returns.
3. Risk-free-rate sensitivity: how Sharpe ratios and the max-Sharpe portfolio change as rf moves.

All results are illustrations based on historical relationships, not forecasts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252
MKT, NASDAQ, TNX = "^GSPC", "^IXIC", "^TNX"
HISTORY_START = "1985-01-01"

# (name, start, end, description). Dates are approximate peak-to-trough windows; edit freely.
HISTORICAL_SCENARIOS = [
    ("Black Monday 1987", "1987-08-25", "1987-12-04", "Programme-trading crash"),
    ("Gulf War recession 1990", "1990-07-16", "1990-10-11", "Oil spike and recession fears"),
    ("1994 bond rout", "1994-02-02", "1994-04-04", "Surprise Fed hikes, sharp rise in yields"),
    ("Asian crisis 1997", "1997-10-07", "1997-10-27", "Asian currency crisis contagion"),
    ("LTCM / Russia 1998", "1998-07-17", "1998-10-08", "Russian default and hedge-fund collapse"),
    ("Dot-com crash, first leg", "2000-03-10", "2000-04-14", "Nasdaq bubble bursts (tech crash)"),
    ("Dot-com bust", "2000-03-24", "2002-10-09", "Full bear market after the tech bubble"),
    ("9/11 shock", "2001-09-10", "2001-09-21", "Markets closed, then sold off hard"),
    ("Global financial crisis", "2007-10-09", "2009-03-09", "Housing and banking crisis"),
    ("Lehman collapse", "2008-09-12", "2008-11-20", "Credit freeze after Lehman failed"),
    ("Flash crash / euro crisis 2010", "2010-04-23", "2010-07-02", "Greek debt crisis and flash crash"),
    ("US downgrade 2011", "2011-07-22", "2011-10-03", "S&P downgrades US debt, euro stress"),
    ("China devaluation 2015", "2015-08-17", "2015-08-25", "Yuan devaluation selloff"),
    ("Volmageddon 2018", "2018-01-26", "2018-02-08", "Volatility spike and rate fears"),
    ("Q4 2018 rate-hike selloff", "2018-09-20", "2018-12-24", "Fed tightening plus trade war"),
    ("COVID crash", "2020-02-19", "2020-03-23", "Pandemic shock, fastest bear market ever"),
    ("2022 tech selloff", "2021-11-19", "2022-12-28", "Nasdaq peak to trough as rates surged"),
    ("2022 rate-hike bear market", "2022-01-03", "2022-10-12", "Inflation and aggressive Fed hikes"),
    ("SVB banking crisis 2023", "2023-03-08", "2023-03-15", "Regional bank failures"),
    ("2023 yield spike", "2023-07-31", "2023-10-27", "10y yield jumps toward 5%"),
    ("2025 tariff shock", "2025-02-19", "2025-04-08", "Tariff escalation selloff"),
]

FACTOR_COLS = ["Market", "Tech spread", "10y yield (pp)"]

# name -> (S&P 500 move, tech spread = Nasdaq minus S&P, change in 10y yield in percentage points, note).
# The market co-moves are assumptions, not estimated relationships. Edit freely.
HYPOTHETICAL_SCENARIOS = {
    "Tech correction": (-0.10, -0.10, 0.0, "Nasdaq about 20% down, S&P 10% down"),
    "Tech crash": (-0.25, -0.20, 0.0, "Nasdaq about 45% down, S&P 25% down"),
    "Dot-com repeat": (-0.45, -0.30, 0.0, "Nasdaq about 75% down, S&P 45% down"),
    "Rates +100bp": (-0.04, -0.02, 1.0, "10y yield up 1 percentage point"),
    "Rates +200bp": (-0.08, -0.04, 2.0, "10y yield up 2 percentage points"),
    "Rates +300bp (1994/2022 style)": (-0.15, -0.08, 3.0, "10y yield up 3 percentage points"),
    "Rates -150bp (growth scare)": (-0.15, 0.02, -1.5, "Yields fall as the economy weakens"),
    "Stagflation": (-0.20, -0.05, 2.0, "Falling stocks and rising yields together"),
    "Recession": (-0.30, 0.0, -1.5, "Deep equity bear market with falling yields"),
    "Risk-on rally": (0.20, 0.05, 0.0, "Broad rally led by tech"),
}

DARK = {
    "figure.facecolor": "#0e1117", "axes.facecolor": "#161b22", "savefig.facecolor": "#0e1117",
    "text.color": "#e6edf3", "axes.labelcolor": "#e6edf3", "axes.edgecolor": "#30363d",
    "xtick.color": "#8b949e", "ytick.color": "#8b949e", "grid.color": "#30363d",
    "axes.titlecolor": "#e6edf3", "font.size": 10,
}
COLORS = ["#ffffff", "#4cc9f0", "#ffd60a", "#ff6b6b", "#8ac926", "#ff9f1c"]


# --------------------------------------------------------------------------- #
# Small self-contained optimiser (long-only, per-stock min/max weight)
# --------------------------------------------------------------------------- #
def annual_stats(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    return returns.mean() * TRADING_DAYS, returns.cov() * TRADING_DAYS


def _bounds(n: int, min_w: float, max_w: float):
    if not 0 <= min_w <= max_w <= 1:
        raise ValueError("Need 0 <= min weight <= max weight <= 1.")
    if min_w * n > 1 + 1e-9:
        raise ValueError(f"A {min_w:.0%} minimum weight is impossible with {n} stocks.")
    if max_w * n < 1 - 1e-9:
        raise ValueError(f"A {max_w:.0%} maximum weight is impossible with {n} stocks.")
    return [(min_w, max_w)] * n


def _solve(fun, n, bounds):
    res = minimize(fun, np.repeat(1 / n, n), method="SLSQP", bounds=bounds,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 1000, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"Optimisation failed: {res.message}")
    return res.x


def min_variance(mu, cov, max_w=1.0, min_w=0.0):
    n = len(mu)
    return _solve(lambda w: w @ cov.values @ w, n, _bounds(n, min_w, max_w))


def max_sharpe(mu, cov, rf, max_w=1.0, min_w=0.0):
    n = len(mu)

    def neg_sharpe(w):
        vol = float(np.sqrt(max(w @ cov.values @ w, 1e-16)))
        return -(float(w @ mu.values) - rf) / vol
    return _solve(neg_sharpe, n, _bounds(n, min_w, max_w))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def fetch_history(tickers, start: str = HISTORY_START) -> pd.DataFrame:
    """Daily adjusted closes for the tickers plus the S&P 500, Nasdaq Composite and 10y yield."""
    import yfinance as yf

    symbols = list(dict.fromkeys(list(tickers) + [MKT, NASDAQ, TNX]))
    raw = yf.download(symbols, start=start, auto_adjust=True, progress=False)
    close = raw["Close"]
    close = close.dropna(axis=1, how="all")
    if MKT not in close.columns:
        raise ValueError("Could not download S&P 500 history (^GSPC) from Yahoo Finance.")
    return close.sort_index()


def market_betas(returns: pd.DataFrame, hist: pd.DataFrame) -> pd.Series:
    """Beta of each stock to the S&P 500 over the analysis window (used for proxies)."""
    m = hist[MKT].pct_change().dropna()
    common = returns.index.intersection(m.index)
    if len(common) < 60:
        raise ValueError("Not enough overlap between stock returns and S&P 500 history.")
    mc = m.loc[common]
    return returns.loc[common].apply(lambda r: r.cov(mc) / mc.var())


# --------------------------------------------------------------------------- #
# 1. Historical replay
# --------------------------------------------------------------------------- #
def _usable(series: pd.Series, ref_index: pd.DatetimeIndex) -> bool:
    """True if the stock has prices at (roughly) both ends of the window."""
    s = series.dropna()
    return (len(s) >= 2 and (s.index[0] - ref_index[0]).days <= 7
            and (ref_index[-1] - s.index[-1]).days <= 7)


def replay_scenario(hist, tickers, portfolios: dict, betas: pd.Series, start, end) -> dict | None:
    """Buy-and-hold the given weights through [start, end]. Returns None if S&P data is missing."""
    idx = hist[MKT].loc[start:end].dropna()
    if len(idx) < 2:
        return None
    spx = idx / idx.iloc[0]

    paths, proxied = {}, []
    for t in tickers:
        s = hist[t].loc[start:end].dropna() if t in hist.columns else pd.Series(dtype=float)
        if _usable(s, idx.index):
            paths[t] = (s / s.iloc[0]).reindex(idx.index).ffill().bfill()
        else:
            paths[t] = 1.0 + betas[t] * (spx - 1.0)      # beta x S&P proxy
            proxied.append(t)
    P = pd.DataFrame(paths).clip(lower=0.0)

    nas = hist[NASDAQ].loc[start:end].dropna() if NASDAQ in hist.columns else pd.Series(dtype=float)
    out = {
        "S&P 500": float(spx.iloc[-1] - 1.0),
        "Nasdaq Comp.": float(nas.iloc[-1] / nas.iloc[0] - 1.0) if len(nas) >= 2 else np.nan,
        "returns": {}, "drawdowns": {}, "proxied": proxied,
    }
    for name, w in portfolios.items():
        value = P.mul(w.reindex(P.columns).fillna(0.0), axis=1).sum(axis=1)
        out["returns"][name] = float(value.iloc[-1] / value.iloc[0] - 1.0)
        out["drawdowns"][name] = float((value / value.cummax() - 1.0).min())
    return out


def replay_all(hist, tickers, portfolios: dict, betas: pd.Series, scenarios, total_value: float,
               first: str):
    """Run every scenario. Returns (returns table, drawdown table, skipped scenario names)."""
    rows, dd_rows, skipped = [], [], []
    for name, start, end, _desc in scenarios:
        r = replay_scenario(hist, tickers, portfolios, betas, start, end)
        if r is None:
            skipped.append(name)
            continue
        row = {"Window": f"{start} to {end}", "S&P 500": r["S&P 500"], "Nasdaq Comp.": r["Nasdaq Comp."]}
        row.update(r["returns"])
        row[f"{first} P&L ($)"] = r["returns"][first] * total_value
        row["Proxied stocks"] = ", ".join(r["proxied"]) if r["proxied"] else ""
        rows.append(pd.Series(row, name=name))
        dd = {"S&P 500": np.nan}
        dd.update(r["drawdowns"])
        dd_rows.append(pd.Series(dd, name=name))
    return (pd.DataFrame(rows) if rows else pd.DataFrame(),
            pd.DataFrame(dd_rows) if dd_rows else pd.DataFrame(), skipped)


# --------------------------------------------------------------------------- #
# 2. Hypothetical factor shocks (market, tech spread, interest rates)
# --------------------------------------------------------------------------- #
def estimate_stress_betas(returns: pd.DataFrame, hist: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """OLS of each stock's daily return on S&P return, Nasdaq-minus-S&P spread and 10y yield change.

    Returns (betas with columns FACTOR_COLS, R-squared per stock). The yield beta is the daily
    return per +1.0 percentage point change in the 10y yield, holding the market fixed.
    """
    spx = hist[MKT].pct_change()
    tech = hist[NASDAQ].pct_change() - spx
    dy = hist[TNX].diff()
    if hist[TNX].median() > 20:          # very old Yahoo convention: yield x 10
        dy = dy / 10.0
    F = pd.DataFrame({"Market": spx, "Tech spread": tech, "10y yield (pp)": dy}).dropna()
    common = returns.index.intersection(F.index)
    if len(common) < 120:
        raise ValueError("Not enough overlapping history to estimate stress betas.")
    X = np.column_stack([np.ones(len(common)), F.loc[common].to_numpy(float)])

    betas, r2 = {}, {}
    for t in returns.columns:
        y = returns.loc[common, t].to_numpy(float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        tss = float(((y - y.mean()) ** 2).sum())
        betas[t] = coef[1:]
        r2[t] = 1.0 - float((resid ** 2).sum()) / tss if tss > 0 else np.nan
    return pd.DataFrame.from_dict(betas, orient="index", columns=FACTOR_COLS), pd.Series(r2)


def shock_stock_returns(betas: pd.DataFrame, shock) -> pd.Series:
    """Estimated return of each stock under shock = (S&P move, tech spread, yield change in pp)."""
    return pd.Series(np.maximum(betas.to_numpy() @ np.asarray(shock, float), -1.0), index=betas.index)


def hypothetical_table(betas: pd.DataFrame, portfolios: dict, scenarios: dict) -> pd.DataFrame:
    rows = []
    for name, (mkt, tech, dy, _note) in scenarios.items():
        stock_ret = shock_stock_returns(betas, (mkt, tech, dy))
        row = {"S&P 500 move": mkt, "Tech spread": tech, "10y yield (pp)": dy}
        for pf, w in portfolios.items():
            row[pf] = float((w.reindex(betas.index).fillna(0.0) * stock_ret).sum())
        rows.append(pd.Series(row, name=name))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Risk-free-rate sensitivity
# --------------------------------------------------------------------------- #
def rf_sensitivity(mu: pd.Series, cov: pd.DataFrame, portfolios: dict, rf_grid, max_sharpe_fn,
                   max_w: float, min_w: float):
    """Sharpe of fixed-weight portfolios at each rf, plus the re-optimised tangency portfolio."""
    def sharpe(w, rf):
        w = np.asarray(w, float)
        vol = float(np.sqrt(w @ cov.values @ w))
        return (float(w @ mu.values) - rf) / vol if vol > 0 else np.nan

    sharpe_rows, weight_rows = [], []
    for rf in rf_grid:
        row = {name: sharpe(w.reindex(mu.index).fillna(0.0).values, rf) for name, w in portfolios.items()}
        try:
            w_opt = max_sharpe_fn(mu, cov, rf, max_w, min_w)
            row["Max Sharpe (re-optimised)"] = sharpe(w_opt, rf)
            weight_rows.append(pd.Series(w_opt, index=mu.index, name=rf))
        except Exception:
            row["Max Sharpe (re-optimised)"] = np.nan
            weight_rows.append(pd.Series(np.nan, index=mu.index, name=rf))
        sharpe_rows.append(pd.Series(row, name=rf))
    breakeven = {name: float(w.reindex(mu.index).fillna(0.0).values @ mu.values)
                 for name, w in portfolios.items()}
    return pd.DataFrame(sharpe_rows), pd.DataFrame(weight_rows), pd.Series(breakeven)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot_scenarios(df: pd.DataFrame, cols: list[str], title: str):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context(DARK):
        n, k = len(df), len(cols)
        fig, ax = plt.subplots(figsize=(10, max(3.5, 0.28 * n * k + 1.2)))
        y, h = np.arange(n), 0.8 / k
        for j, c in enumerate(cols):
            ax.barh(y - 0.4 + h * (j + 0.5), df[c] * 100, h, label=c, color=COLORS[j % len(COLORS)])
        ax.set_yticks(y)
        ax.set_yticklabels(df.index)
        ax.invert_yaxis()
        ax.axvline(0, color="#8b949e", lw=0.8)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_title(title, fontsize=12, pad=8)
        ax.grid(axis="x", alpha=0.5)
        leg = ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", loc="best")
        leg.get_frame().set_alpha(0.95)
        fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Streamlit tab
# --------------------------------------------------------------------------- #
def render_stress_tab(*, active, returns, weights, total_value, rf, max_w, min_w, mu, cov,
                      max_sharpe_fn, label="Your portfolio", factor_weights=None, hist=None):
    """Draws the whole 'Stress testing' tab. Call inside `with tab_stress:`."""
    from datetime import date

    import streamlit as st

    usd = lambda v: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"

    portfolios = {c: weights[c].astype(float) for c in weights.columns if not c.startswith("Rebalance")}
    if factor_weights is not None:
        portfolios["Factor portfolio"] = pd.Series(factor_weights).reindex(weights.index).fillna(0.0)
    pf_names = list(portfolios)

    st.caption("Stress tests show how today's holdings might behave in past crashes and in hypothetical "
               "shocks. They are illustrations based on historical relationships, not forecasts. "
               "Every scenario is applied to your portfolio and to the optimised portfolios.")

    @st.cache_data(show_spinner=False, ttl=6 * 3600)
    def _history(tickers: tuple) -> pd.DataFrame:
        return fetch_history(list(tickers))

    if hist is None:
        c1, c2 = st.columns([1.4, 4], vertical_alignment="center")
        if c1.button("Load market history", type="primary", key="stress_load"):
            try:
                with st.spinner("Downloading long price history (1985 to today). This can take a minute..."):
                    st.session_state["stress_hist"] = _history(tuple(active))
                    st.session_state["stress_hist_tickers"] = frozenset(active)
            except Exception as e:
                st.error(f"History download failed: {e}")
        hist = st.session_state.get("stress_hist")
        if hist is not None and st.session_state.get("stress_hist_tickers") != frozenset(active):
            hist = None
            st.warning("Your stocks changed since the history was loaded. Click **Load market history** again.")
        c2.caption("Needed for the crash replay and the tech/rate shocks. The risk-free-rate tab works without it.")

    t_hist, t_hypo, t_rf = st.tabs(["Historical crashes", "Tech crash & rate shocks", "Risk-free rate"])

    # --------------------------------------------------------------- historical
    def _hist_body():
        if hist is None:
            st.info("Click **Load market history** above to run the historical crashes.")
        else:
            try:
                betas_m = market_betas(returns[active], hist)
            except Exception as e:
                st.error(str(e))
                return
            names = [s[0] for s in HISTORICAL_SCENARIOS]
            chosen = st.multiselect("Crash scenarios", names, default=names, key="stress_pick")
            scenarios = [s for s in HISTORICAL_SCENARIOS if s[0] in chosen]

            with st.expander("Add your own date window"):
                d1, d2, d3 = st.columns(3)
                cs = d1.date_input("Start", value=date(2022, 1, 3), key="stress_cs")
                ce = d2.date_input("End", value=date(2022, 10, 12), key="stress_ce")
                cn = d3.text_input("Name", value="My scenario", key="stress_cn")
                if cs < ce:
                    scenarios = scenarios + [(cn, str(cs), str(ce), "Custom window")]
                else:
                    st.warning("Start must be before end.")

            ret_df, dd_df, skipped = replay_all(hist, active, portfolios, betas_m, scenarios,
                                                total_value, label)
            if skipped:
                st.caption("Skipped (no S&P 500 data in that window): " + ", ".join(skipped))
            if ret_df.empty:
                st.warning("No scenarios to show.")
            else:
                money_col = f"{label} P&L ($)"
                fmt = {c: "{:.1%}" for c in ["S&P 500", "Nasdaq Comp."] + pf_names}
                fmt[money_col] = usd
                st.dataframe(ret_df.style.format(fmt, na_rep="n/a"), width="stretch")
                worst = ret_df[label].idxmin()
                st.caption(f"Worst scenario for {label}: **{worst}** ({ret_df.loc[worst, label]:.1%}, "
                           f"{usd(ret_df.loc[worst, money_col])}). Returns are buy-and-hold over each "
                           "window using your current weights. Stocks that did not exist or lack data "
                           "in a window are proxied by beta x S&P 500 return and listed in "
                           "'Proxied stocks'; treat those rows as rough.")
                show_cols = [label, "S&P 500", "Nasdaq Comp."]
                st.pyplot(plot_scenarios(ret_df, show_cols, f"{label} vs the indices, by scenario"))
                with st.expander("Maximum drawdown inside each window"):
                    st.dataframe(dd_df.style.format("{:.1%}", na_rep="n/a"), width="stretch")
            with st.expander("Scenario descriptions"):
                st.markdown("\n".join(f"- **{n}** ({s} to {e}): {d}" for n, s, e, d in HISTORICAL_SCENARIOS))

    with t_hist:
        _hist_body()

    # --------------------------------------------------------------- hypothetical
    def _hypo_body():
        if hist is None:
            st.info("Click **Load market history** above to estimate each stock's sensitivity to the "
                    "market, the tech spread and interest rates.")
        else:
            try:
                sbetas, sr2 = estimate_stress_betas(returns[active], hist)
            except Exception as e:
                st.error(str(e))
                return

            st.caption("Each stock's return is modelled as a linear function of three moves: the S&P 500, "
                       "the **tech spread** (Nasdaq Composite minus S&P 500 return) and the change in the "
                       "10-year Treasury yield. The market co-moves in each scenario are assumptions you "
                       "can change. Linear betas extrapolated to large shocks are crude.")

            table = hypothetical_table(sbetas, portfolios, HYPOTHETICAL_SCENARIOS)
            fmt = {"S&P 500 move": "{:+.0%}", "Tech spread": "{:+.0%}", "10y yield (pp)": "{:+.1f}"}
            fmt.update({c: "{:.1%}" for c in pf_names})
            st.dataframe(table.style.format(fmt), width="stretch")
            st.pyplot(plot_scenarios(table, [label] + [c for c in pf_names if c != label][:2],
                                     "Estimated portfolio return by hypothetical scenario"))

            st.markdown("**Build your own scenario**")
            s1, s2, s3 = st.columns(3)
            m_sh = s1.slider("S&P 500 move (%)", -60, 30, -20, 1, key="stress_m") / 100
            t_sh = s2.slider("Tech spread: Nasdaq minus S&P (%)", -40, 20, -10, 1, key="stress_t") / 100
            r_sh = s3.slider("Change in 10y yield (pp)", -3.0, 4.0, 1.0, 0.25, key="stress_r")
            stock_ret = shock_stock_returns(sbetas, (m_sh, t_sh, r_sh))
            custom = {pf: float((w.reindex(sbetas.index).fillna(0.0) * stock_ret).sum())
                      for pf, w in portfolios.items()}
            cols = st.columns(len(custom))
            for col, (pf, v) in zip(cols, custom.items()):
                col.metric(pf, f"{v:.1%}", delta=usd(v * total_value) if pf == label else None)

            impact = pd.DataFrame({
                "Estimated return": stock_ret,
                "Weight": portfolios[label].reindex(sbetas.index),
                "Contribution": stock_ret * portfolios[label].reindex(sbetas.index),
            }).sort_values("Contribution")
            st.dataframe(impact.style.format({"Estimated return": "{:.1%}", "Weight": "{:.1%}",
                                              "Contribution": "{:.2%}"}), width="content")

            with st.expander("Stress betas (what drives these results)"):
                bt = sbetas.copy()
                bt["R-squared"] = sr2
                st.dataframe(bt.style.format("{:.3f}"), width="stretch")
                st.caption("Market: return per +100% S&P move. Tech spread: extra return per +100% "
                           "Nasdaq-minus-S&P spread. 10y yield: daily return per +1 percentage point "
                           "rise in the 10y yield, holding the market fixed (usually negative for "
                           "growth stocks).")

    with t_hypo:
        _hypo_body()

    # --------------------------------------------------------------- risk-free
    with t_rf:
        st.caption("A higher risk-free rate lowers every Sharpe ratio and can change which portfolio is "
                   "best. Historical mean returns are held fixed here; the effect of rising rates on "
                   "stock *prices* is covered in the rate scenarios on the previous tab.")
        grid = [round(x, 3) for x in np.arange(0.0, 0.1001, 0.01)]
        sh_df, w_df, breakeven = rf_sensitivity(mu, cov, portfolios, grid, max_sharpe_fn, max_w, min_w)

        b = st.columns(len(breakeven))
        for col, (pf, v) in zip(b, breakeven.items()):
            col.metric(f"{pf}: break-even rf", f"{v:.1%}",
                       help="Expected return of the portfolio. If the risk-free rate exceeds it, cash beats the portfolio.")
        st.markdown("**Sharpe ratio at different risk-free rates**")
        sh_show = sh_df.copy()
        sh_show.index = [f"{r:.0%}" for r in sh_show.index]
        sh_show.index.name = "Risk-free rate"
        st.dataframe(sh_show.style.format("{:.2f}", na_rep="n/a"), width="stretch")
        st.line_chart(sh_show, height=280)
        st.markdown("**Max-Sharpe weights re-optimised at each risk-free rate**")
        w_show = w_df.copy()
        w_show.index = [f"{r:.0%}" for r in w_show.index]
        w_show.index.name = "Risk-free rate"
        st.dataframe(w_show.style.format("{:.1%}", na_rep="n/a"), width="stretch")
        st.caption(f"The sidebar risk-free rate is {rf:.1%}. The weight bounds from the sidebar "
                   f"({min_w:.0%} to {max_w:.0%} per stock) apply to the re-optimised portfolios.")
