"""Streamlit front end for the MPT analysis. Run: streamlit run app.py"""
import io

import pandas as pd
import streamlit as st

from mpt_analysis import DEFAULT_PORTFOLIO, fetch_returns, load_portfolio, plot_results, run_analysis

st.set_page_config(page_title="Portfolio MPT Analysis", layout="wide")
st.title("Portfolio Analysis: Modern Portfolio Theory")

# ---- Sidebar controls ----
st.sidebar.header("Settings")
years = st.sidebar.slider("Years of history", 1, 10, 5)
rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.04, 0.005, format="%.3f")
max_w = st.sidebar.slider("Max weight per stock", 0.10, 1.00, 0.30, 0.05)
upload = st.sidebar.file_uploader("Use a different portfolio CSV (optional)", type="csv")


def source():
    # fresh file-like object each call, since reading consumes it
    return io.BytesIO(upload.getvalue()) if upload else DEFAULT_PORTFOLIO


@st.cache_data(show_spinner="Downloading price history...")
def get_returns(tickers: tuple, years: int) -> pd.DataFrame:
    return fetch_returns(list(tickers), years)


holdings = load_portfolio(source())
returns = get_returns(tuple(holdings.index), years)
res = run_analysis(source(), years, rf, max_w, returns=returns)

# ---- Holdings ----
st.subheader("Holdings")
c1, c2, c3 = st.columns(3)
c1.metric("Market value", f"${holdings['market_value'].sum():,.0f}")
c2.metric("Total gain", f"${holdings['gain'].sum():,.0f}")
c3.metric("Largest position", f"{holdings['weight'].idxmax()} ({holdings['weight'].max():.0%})")
st.dataframe(
    holdings[["company", "shares", "purchase_price", "current_price", "market_value", "gain_pct", "weight"]]
    .style.format({"purchase_price": "${:,.2f}", "current_price": "${:,.2f}", "market_value": "${:,.0f}",
                   "gain_pct": "{:.0%}", "weight": "{:.1%}"}),
    use_container_width=True,
)

# ---- MPT results ----
st.subheader("Current vs optimised portfolios")
st.dataframe(res["summary"].style.format("{:.3f}"), use_container_width=True)

left, right = st.columns([3, 2])
with left:
    st.pyplot(plot_results(res))
with right:
    st.markdown("**Weights and suggested rebalance**")
    st.dataframe(
        res["weights"].style.format({"Current": "{:.1%}", "Min Variance": "{:.1%}",
                                     "Max Sharpe": "{:.1%}", "Rebalance to Max Sharpe ($)": "${:,.0f}"}),
        use_container_width=True,
    )

st.subheader("Correlation matrix")
st.dataframe(res["corr"].style.background_gradient(cmap="RdYlGn_r", vmin=-1, vmax=1).format("{:.2f}"),
             use_container_width=True)

st.caption("Based on historical returns, which do not predict the future. Not financial advice.")
