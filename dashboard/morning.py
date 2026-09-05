"""
dashboard/morning.py  --  the Morning Dashboard (Streamlit, local, read-only).

Run from the repo root:
    streamlit run dashboard/morning.py

What it shows each morning:
  1. Your portfolio P&L (LIVE via Groww SDK if credentials are in .env, else PAPER
     from data/portfolio.json) -- total, per-stock, day change, exposure.
  2. RULE-BASED ALERTS on your holdings: stop hit / target hit / time-stop /
     drawdown / daily-loss halt. These are hard rules firing, not opinions.
  3. Today's ranked opportunities with EV after costs. Most days: NO TRADE.
  4. Risk-limit status.

This app never places orders and is not investment advice.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from equity.alerts import evaluate, notify  # noqa: E402
from equity.data import DEFAULT_UNIVERSE, load_universe  # noqa: E402
from equity.labeling import BarrierParams  # noqa: E402
from equity.portfolio import assign_levels, fetch_prices, load_holdings, summarize  # noqa: E402
from equity.risk import PortfolioState, RiskLimits  # noqa: E402
from equity.scan import opportunity_card, scan, train_or_load  # noqa: E402

st.set_page_config(page_title="Morning Dashboard", page_icon="📈", layout="wide")
LIMITS = RiskLimits()
PARAMS = BarrierParams(stop_mult=1.5, rr=3.0, max_holding=20)


@st.cache_data(ttl=6 * 3600, show_spinner="Loading market history…")
def _universe():
    return load_universe(DEFAULT_UNIVERSE, start="2015-01-01", end=date.today().isoformat())


@st.cache_resource(show_spinner="Training / loading the scan model…")
def _bundle():
    return train_or_load(_universe(), PARAMS)


# ----------------------------------------------------------------------------
st.title("📈 Morning Dashboard")
holdings, mode = load_holdings()
badge = "🟢 LIVE (Groww, read-only)" if mode == "LIVE" else "🟡 PAPER (data/portfolio.json)"
st.caption(f"{date.today():%A, %d %B %Y} · {badge} · prices = "
           f"{'live LTP' if mode == 'LIVE' else 'last daily close'} · no orders are ever placed")

frames = fetch_prices(holdings, mode)
assign_levels(holdings, frames, PARAMS.stop_mult, PARAMS.rr)
hdf, totals = summarize(holdings)

state = PortfolioState(open_positions=totals["n"], pnl_today=totals["day_pnl"],
                       equity=totals["value"], peak_equity=max(totals["value"], totals["cost"]))

# ---- 1. P&L --------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Portfolio value", f"₹{totals['value']:,.0f}")
c2.metric("Total P&L", f"₹{totals['pnl']:+,.0f}",
          f"{(totals['pnl'] / totals['cost'] * 100) if totals['cost'] else 0:+.2f}%")
c3.metric("Today's P&L", f"₹{totals['day_pnl']:+,.0f}")
c4.metric("Open positions", f"{totals['n']} / {LIMITS.max_positions}")

# ---- 2. Alerts -----------------------------------------------------------
st.subheader("🚨 Alerts (rules, not opinions)")
alerts = evaluate(hdf, totals, state, LIMITS, PARAMS.max_holding) if len(hdf) else []
if not alerts:
    st.success("No rule-based alerts. Nothing requires action today.")
for a in alerts:
    (st.error if a.level == "EXIT" else st.warning if a.level == "WARN" else st.info)(
        f"**{a.level} · {a.rule}** — {a.message}")
if alerts and st.button("Send these alerts to my configured channels"):
    st.json(notify(alerts))

# ---- 3. Holdings ---------------------------------------------------------
st.subheader("💼 Holdings")
if len(hdf):
    show = hdf[["symbol", "qty", "avg", "ltp", "pnl", "pnl_pct", "day_pnl", "stop", "target",
                "days_held", "weight_pct"]].copy()
    st.dataframe(show.style.format({"avg": "{:.2f}", "ltp": "{:.2f}", "pnl": "₹{:+,.0f}",
                                    "pnl_pct": "{:+.2f}%", "day_pnl": "₹{:+,.0f}", "stop": "{:.2f}",
                                    "target": "{:.2f}", "weight_pct": "{:.0f}%"}),
                 use_container_width=True, hide_index=True)
else:
    st.info("No holdings found. Add some to data/portfolio.json (see data/portfolio.example.json) "
            "or put your Groww API credentials in a local .env for live mode.")

# ---- 4. Opportunities ----------------------------------------------------
st.subheader("🔍 Today's ranked opportunities")
st.caption("Ranked by expected value after **delivery** costs. Entry is an estimate of tomorrow's "
           "open. See docs/equity_findings.md: at ₹3,000 the honest default is NO TRADE.")
with st.spinner("Scanning universe…"):
    opps = scan(_universe(), _bundle(), LIMITS, state)
if len(opps):
    trades = opps[opps["decision"] == "TRADE"]
    if len(trades):
        st.warning(f"{len(trades)} setup(s) passed every hard gate. Review the card before acting.")
    else:
        st.success("**NO TRADE today** — no setup clears R:R ≥ 1:3, positive EV after costs, "
                   "liquidity, and risk limits. That is the system working as designed.")
    st.dataframe(opps[["symbol", "decision", "strength", "p_target_oos", "model_score", "ev_delivery",
                       "ev_intraday_ref", "entry_est", "stop", "target", "shares", "capital",
                       "planned_loss", "potential_profit", "liquidity_cr", "reasons"]],
                 use_container_width=True, hide_index=True)
    pick = st.selectbox("Show opportunity card for", opps["symbol"].tolist())
    st.code(opportunity_card(opps[opps["symbol"] == pick].iloc[0]))

# ---- 5. Risk limits ------------------------------------------------------
with st.expander("🛡️ Hard risk limits in force"):
    st.json({
        "max capital / position": LIMITS.max_capital, "planned risk / trade": LIMITS.risk_budget,
        "min R:R": LIMITS.min_rr, "max positions": LIMITS.max_positions,
        "max trades / day": LIMITS.max_trades_per_day, "max daily loss": LIMITS.max_daily_loss,
        "max weekly loss": LIMITS.max_weekly_loss, "max drawdown": f"{LIMITS.max_drawdown*100:.0f}%",
        "min liquidity (cr/day)": LIMITS.min_turnover_cr, "current drawdown": f"{state.drawdown*100:.1f}%",
    })

st.divider()
st.caption("This tool is read-only decision support built from your own rules and historical data. "
           "It is not investment advice, it does not guarantee profits, and it never places orders. "
           "Out-of-sample evidence so far says ₹3,000 delivery trading is net-negative after costs.")
