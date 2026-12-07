"""
Modern Portfolio Theory (MPT) analysis.

The Streamlit page starts with a BLANK portfolio. The user searches the full list of
US-listed stocks (NASDAQ, NYSE, NYSE American) and adds them with a share count.
Every position is valued at a price snapshot (Yahoo Finance quotes, refreshed on demand), and all
calculations (value, weights, MPT metrics, rebalance amounts, CVaR) recalculate from them.

The stock list comes from the official Nasdaq Trader symbol directory (refreshed daily) and
is cached to data/us_tickers.csv so the app still works if the site is briefly unreachable.

The command-line version (python app.py) still reads holdings from data/portfolio.csv.

Usage:
    streamlit run app.py        # blank portfolio, full US universe, price snapshot (Streamlit >= 1.50)
    python app.py               # CLI using data/portfolio.csv
    python app.py --years 5 --rf 0.04 --max-weight 0.30 --min-weight 0.05 --save
"""
from __future__ import annotations

import argparse
import html
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

TRADING_DAYS = 252
DEFAULT_PORTFOLIO = Path(__file__).parent / "data" / "portfolio.csv"
DEFAULT_MIN_WEIGHT = 0.05   # every stock in the optimised portfolios gets at least this share

# --- US stock universe (official Nasdaq Trader symbol directory) ---
NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
UNIVERSE_CACHE = Path(__file__).parent / "data" / "us_tickers.csv"
EXCHANGE_NAMES = {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX", "V": "IEX"}
_NOT_COMMON = re.compile(r"\b(warrants?|rights?|units?|preferred|notes?|debentures?|depositary)\b", re.I)

# Short fallback list, only used if the symbol directory can't be downloaded and nothing is cached
FALLBACK_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "JNJ",
                    "WMT", "XOM", "KO", "DIS", "NFLX", "AMD", "BRK-B", "PG", "UNH", "HD"]

# Dark theme palette
BG = "#0e1117"
PANEL = "#161b22"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GRID = "#30363d"
DARK_RC = {
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "axes.titlecolor": TEXT, "font.size": 11,
}

# Page styling: narrower content width, tidy metric cards, aligned table cells
APP_CSS = """
<style>
.block-container {max-width: 1280px; padding-top: 2.2rem; padding-bottom: 3rem;}
h1 {font-size: 2rem !important; margin-bottom: 0.2rem;}
h2, h3 {margin-top: 0.4rem !important;}
div[data-testid="stMetric"] {
    background: rgba(128,128,128,0.07); border: 1px solid rgba(128,128,128,0.22);
    border-radius: 10px; padding: 10px 14px;
}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
div[data-testid="stNumberInput"] input {text-align: right;}
.cell {display: flex; align-items: center; min-height: 40px; font-size: 0.95rem;
       white-space: nowrap; overflow: hidden;}
       white-space: nowrap;}
.cell.left {overflow: hidden;}
.cell.right {justify-content: flex-end; text-align: right;}
.cell.head {font-weight: 600; font-size: 0.75rem; text-transform: uppercase;
            letter-spacing: 0.05em; opacity: 0.65; min-height: 28px;}
@@ -508,12 +509,34 @@
    def remove_stock(t):
        st.session_state["added"].pop(t, None)
        st.session_state.pop(f"sh_{t}", None)
        st.session_state.pop(f"wt_{t}", None)

    def clear_added():
        for t in list(st.session_state["added"]):
            st.session_state.pop(f"sh_{t}", None)
            st.session_state.pop(f"wt_{t}", None)
        st.session_state["added"] = {}

    def set_target_weight(t):
        """Resize shares so stock t reaches the typed weight. Other stocks scale
        proportionally, so the total portfolio value stays the same."""
        px_map = st.session_state.get("_px", {})
        added_ = st.session_state["added"]
        keys = [k for k in added_ if k in px_map]
        vals = {k: float(st.session_state.get(f"sh_{k}", added_[k])) * px_map[k] for k in keys}
        V = sum(vals.values())
        if t not in vals or V <= 0:
            return
        others = V - vals[t]
        if others <= 0:          # nothing else to trade off against
            return
        target = float(st.session_state.get(f"wt_{t}", 0.0)) / 100
        for k in keys:
            new_val = target * V if k == t else vals[k] * (V - target * V) / others
            s = round(new_val / px_map[k], 4)
            st.session_state[f"sh_{k}"] = s
            added_[k] = s

    # ---- Add stocks card ----
    with st.container(border=True):
        st.markdown("**Add stocks**")
@@ -571,6 +594,7 @@
    for t in bad:
        st.session_state["added"].pop(t, None)
        st.session_state.pop(f"sh_{t}", None)
        st.session_state.pop(f"wt_{t}", None)
    if bad:
        st.warning(f"No price data found for: {', '.join(bad)}. They were not added.")
    if not st.session_state["added"]:
@@ -621,66 +645,70 @@
    company = pd.Series({t: names.get(t) or t for t in all_t})
    purchase = price.copy()  # no cost basis for a blank portfolio

    # ---- Holdings card: aligned table (left) + key figures (right) ----
    widths = [3.0, 1.2, 1.3, 1.5, 1.0, 0.6]
    # ---- Holdings: summary figures on top, full-width table below ----
    widths = [2.6, 1.3, 1.4, 1.9, 1.5, 0.5]
    shares, weight_slots = {}, {}
    tbl_col, kpi_col = st.columns([3.2, 1.2])

    with tbl_col:
        with st.container(border=True):
            h1, h2 = st.columns([4, 1], vertical_alignment="center")
            h1.markdown("**Your holdings**")
            h2.button("Clear all", on_click=clear_added, key="clear_btn", width="stretch")

            head = st.columns(widths, vertical_alignment="center")
            for col, (name, al) in zip(head, [("Stock", "left"), ("Price snapshot", "right"), ("Shares", "right"),
                                              ("Value", "right"), ("Weight", "right"), ("", "left")]):
                cell(col, name, al, head=True)

            for t in all_t:
                r = st.columns(widths, vertical_alignment="center")
                nm = company[t] if company[t] != t else ""
                cell(r[0], f"<span style='font-weight:600'>{html.escape(t)}</span>"
                           f"<span class='sub'>{html.escape(nm)}</span>")
                cell(r[1], money(price[t]), "right")
                shares[t] = r[2].number_input(f"Shares of {t}", min_value=0.0, value=float(added[t]), step=1.0,
                                              format="%g", key=f"sh_{t}", label_visibility="collapsed")
                cell(r[3], money(shares[t] * price[t]), "right")
                weight_slots[t] = r[4].empty()
                r[5].button("✕", key=f"rm_{t}", on_click=remove_stock, args=(t,), help=f"Remove {t}",
                            type="tertiary")

            active = [t for t in all_t if shares[t] > 0]
            total_shares = sum(shares[t] for t in active)
            total = sum(shares[t] * price[t] for t in active)

            for t in all_t:
                w = (shares[t] * price[t] / total) if total > 0 else 0.0
                cell(weight_slots[t], f"{w:.1%}", "right")

            st.divider()
            tr = st.columns(widths, vertical_alignment="center")
            cell(tr[0], "Total", bold=True)
            cell(tr[2], f"{total_shares:,.2f}", "right", bold=True)
            cell(tr[3], money(total), "right", bold=True)
            cell(tr[4], "100.0%" if total > 0 else "–", "right", bold=True)

    with kpi_col:
        st.metric("Total value", f"${total:,.2f}")
        st.metric("Stocks in portfolio", f"{len(active)}")
    for t in all_t:
        st.session_state.setdefault(f"sh_{t}", float(added[t]))
    st.session_state["_px"] = price.to_dict()     # used by set_target_weight

    k1, k2, k3 = st.columns([1, 1, 2])           # filled in after the totals are known

    with st.container(border=True):
        h1, h2 = st.columns([5, 1], vertical_alignment="center")
        h1.markdown("**Your holdings**")
        h2.button("Clear all", on_click=clear_added, key="clear_btn", width="stretch")

        head = st.columns(widths, vertical_alignment="center")
        for col, (name, al) in zip(head, [("Stock", "left"), ("Price snapshot", "right"), ("Shares", "right"),
                                          ("Value", "right"), ("Weight %", "right"), ("", "left")]):
            cell(col, name, al, head=True)

        for t in all_t:
            r = st.columns(widths, vertical_alignment="center")
            nm = company[t] if company[t] != t else ""
            cell(r[0], f"<span style='font-weight:600'>{html.escape(t)}</span>"
                       f"<span class='sub'>{html.escape(nm)}</span>")
            cell(r[1], money(price[t]), "right")
            shares[t] = r[2].number_input(f"Shares of {t}", min_value=0.0, step=1.0,
                                          format="%g", key=f"sh_{t}", label_visibility="collapsed")
            cell(r[3], money(shares[t] * price[t]), "right")
            weight_slots[t] = r[4].empty()
            r[5].button("✕", key=f"rm_{t}", on_click=remove_stock, args=(t,), help=f"Remove {t}",
                        type="tertiary")

        active = [t for t in all_t if shares[t] > 0]
        total_shares = sum(shares[t] for t in active)
        total = sum(shares[t] * price[t] for t in active)

        for t in all_t:
            w = (shares[t] * price[t] / total) if total > 0 else 0.0
            st.session_state[f"wt_{t}"] = round(w * 100, 1)      # keep the box in sync with the shares
            weight_slots[t].number_input(f"Target weight of {t} (%)", min_value=0.0, max_value=100.0,
                                         step=1.0, format="%.1f", key=f"wt_{t}",
                                         on_change=set_target_weight, args=(t,),
                                         label_visibility="collapsed")

        st.divider()
        tr = st.columns(widths, vertical_alignment="center")
        cell(tr[0], "Total", bold=True)
        cell(tr[2], f"{total_shares:,.2f}", "right", bold=True)
        cell(tr[3], money(total), "right", bold=True)
        cell(tr[4], "100.0%" if total > 0 else "–", "right", bold=True)

    k1.metric("Total value", f"${total:,.2f}")
    k2.metric("Stocks in portfolio", f"{len(active)}")
    with k3:
        snapshot_time = st.session_state.get("price_snapshot_time")
        if snapshot_time:
            st.markdown(
                f"<span class='pill'>Price snapshot · {snapshot_time:%d %b %Y %H:%M:%S}</span>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"{len(live)}/{len(all_t)} tickers have a fetched quote. "
                "Prices remain fixed until you click Refresh stock prices; missing quotes use the last close."
            )
            st.markdown(f"<span class='pill'>Price snapshot · {snapshot_time:%d %b %Y %H:%M:%S}</span>",
                        unsafe_allow_html=True)
            st.caption(f"{len(live)}/{len(all_t)} tickers have a fetched quote. "
                       "Prices remain fixed until you click Refresh stock prices; missing quotes use the last close.")
        else:
            st.markdown("<span class='pill'>Historical closing prices</span>", unsafe_allow_html=True)
            st.caption(f"Prices are the last close on {prices_ff.index[-1]:%d %b %Y}. Click Refresh stock prices to request quotes.")
            st.caption(f"Prices are the last close on {prices_ff.index[-1]:%d %b %Y}. "
                       "Click Refresh stock prices to request quotes.")

    n = len(active)
    if n < 2:
