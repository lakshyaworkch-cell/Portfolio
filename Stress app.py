
"""Standalone stress-testing page (separate from app.py).

Run:  streamlit run stress_app.py

Enter your holdings (ticker + shares), load market history, and stress test the portfolio against
historical crashes, hypothetical tech-crash / interest-rate shocks, and risk-free-rate changes.
Needs stress_test.py in the same folder. It does not import or depend on app.py.
Positions are valued at the last close in the downloaded history.
"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from stress_test import (annual_stats, fetch_history, max_sharpe, min_variance,
                         render_stress_tab)

st.set_page_config(page_title="Portfolio Stress Testing", layout="wide")
st.markdown(
    """<style>
    .block-container {max-width: 1280px; padding-top: 2.2rem; padding-bottom: 3rem;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,0.07);
        border: 1px solid rgba(128,128,128,0.22); border-radius: 10px; padding: 10px 14px;}
    </style>""",
    unsafe_allow_html=True,
)
st.title("Portfolio Stress Testing")
st.caption("Historical crashes, tech-crash and interest-rate shocks, and risk-free-rate sensitivity. "
           "Illustrations based on historical relationships, not forecasts. Not financial advice.")

# ---- Sidebar ----
st.sidebar.header("Settings")
years = st.sidebar.slider("Years of history for betas and optimisation", 1, 10, 5)
rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.04, 0.005, format="%.3f")
max_w = st.sidebar.slider("Max weight per stock", 0.10, 1.00, 0.30, 0.05)
min_pct = st.sidebar.slider("Min weight per stock (%)", 0, 20, 5, 1)
min_w = min_pct / 100

# ---- Holdings input ----
# If this file is used as a page next to app.py, reuse the portfolio built there.
seed = st.session_state.get("added") or {}
seed_df = pd.DataFrame({"Ticker": list(seed), "Shares": [float(v) for v in seed.values()]}) \
    if seed else pd.DataFrame({"Ticker": pd.Series(dtype=str), "Shares": pd.Series(dtype=float)})

st.markdown("**Your holdings**")
edited = st.data_editor(
    seed_df, num_rows="dynamic", key="stress_holdings", width="stretch",
    column_config={
        "Ticker": st.column_config.TextColumn("Ticker", help="US ticker, e.g. NVDA or BRK-B"),
        "Shares": st.column_config.NumberColumn("Shares", min_value=0.0, step=1.0, format="%g"),
    },
)

holdings: dict[str, float] = {}
for t, s in zip(edited["Ticker"], edited["Shares"]):
    t = str(t or "").strip().upper().replace(".", "-")
    if re.fullmatch(r"[A-Z0-9\-]{1,10}", t) and pd.notna(s) and float(s) > 0:
        holdings[t] = holdings.get(t, 0.0) + float(s)

if len(holdings) < 2:
    st.info("Add at least 2 tickers with shares above zero in the table above.")
    st.stop()

tickers = tuple(holdings)


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load_history(tick: tuple) -> pd.DataFrame:
    return fetch_history(list(tick))


if st.button("Load market history and run", type="primary"):
    try:
        with st.spinner("Downloading price history from 1985 to today. This can take a minute..."):
            st.session_state["sa_hist"] = load_history(tickers)
            st.session_state["sa_tickers"] = frozenset(tickers)
    except Exception as e:
        st.error(f"History download failed: {e}")
        st.stop()

hist = st.session_state.get("sa_hist")
if hist is None:
    st.info("Click **Load market history and run** to start.")
    st.stop()
if st.session_state.get("sa_tickers") != frozenset(tickers):
    st.warning("Your tickers changed since the history was loaded. Click **Load market history and run** again.")
    st.stop()

# ---- Prepare data ----
missing = [t for t in tickers if t not in hist.columns]
if missing:
    st.warning(f"No price data found for: {', '.join(missing)}. They were left out.")
active = [t for t in tickers if t in hist.columns]
if len(active) < 2:
    st.error("Need at least 2 stocks with price data.")
    st.stop()

closes = hist[active].ffill()
price = closes.iloc[-1]
shares = pd.Series({t: holdings[t] for t in active})
values = shares * price
total = float(values.sum())
cur_w = values / total

window_start = closes.index[-1] - pd.DateOffset(years=years)
returns = closes.pct_change().loc[window_start:].dropna()
if len(returns) < 60:
    st.error("Not enough overlapping price history for these stocks. Try removing the newest one.")
    st.stop()
span = (returns.index[-1] - returns.index[0]).days / 365.25
if span < years - 0.5:
    st.warning(f"The estimation window is {span:.1f} years, shorter than the {years} you chose, "
               "because one of the stocks has a shorter history.")

n = len(active)
if min_w > max_w or min_w * n > 1 or max_w * n < 1:
    st.error(f"With {n} stocks the weight limits must satisfy {1 / n:.0%} within "
             f"[{min_w:.0%}, {max_w:.0%}]. Adjust the sidebar sliders.")
    st.stop()

mu, cov = annual_stats(returns)
try:
    w_min = min_variance(mu, cov, max_w, min_w)
    w_sharpe = max_sharpe(mu, cov, rf, max_w, min_w)
except Exception as e:
    st.error(f"Optimisation failed for these settings: {e}")
    st.stop()

weights = pd.DataFrame({"Your portfolio": cur_w.values, "Min Variance": w_min, "Max Sharpe": w_sharpe},
                       index=active)

k1, k2, k3 = st.columns(3)
k1.metric("Portfolio value (last close)", f"${total:,.2f}")
k2.metric("Stocks", f"{n}")
k3.metric("Estimation window", f"{returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y}")

render_stress_tab(
    active=active, returns=returns, weights=weights, total_value=total, rf=rf, max_w=max_w,
    min_w=min_w, mu=mu, cov=cov, max_sharpe_fn=max_sharpe, label="Your portfolio", hist=hist,
)
