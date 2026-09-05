"""
equity/daily.py  --  headless morning run (for a scheduler; no UI).

    python -m equity.daily            # print the report
    python -m equity.daily --notify   # also send alerts via configured channels

Does everything the dashboard does, as text: portfolio P&L, rule-based alerts,
and the ranked scan. Never places orders.
"""
from __future__ import annotations

import argparse
import warnings
from datetime import date

from equity.alerts import evaluate, format_alerts, notify
from equity.data import DEFAULT_UNIVERSE, load_universe
from equity.labeling import BarrierParams
from equity.portfolio import assign_levels, fetch_prices, load_holdings, summarize
from equity.risk import PortfolioState, RiskLimits
from equity.scan import opportunity_card, scan, train_or_load

PARAMS = BarrierParams(stop_mult=1.5, rr=3.0, max_holding=20)


def run(send: bool = False) -> None:
    warnings.filterwarnings("ignore")
    limits = RiskLimits()
    holdings, mode = load_holdings()
    frames = fetch_prices(holdings, mode)
    assign_levels(holdings, frames, PARAMS.stop_mult, PARAMS.rr)
    hdf, tot = summarize(holdings)
    state = PortfolioState(open_positions=tot["n"], pnl_today=tot["day_pnl"],
                           equity=tot["value"], peak_equity=max(tot["value"], tot["cost"]))

    print(f"=== MORNING REPORT {date.today():%Y-%m-%d} [{mode}] ===")
    print(f"portfolio value Rs.{tot['value']:,.0f} | total P&L Rs.{tot['pnl']:+,.0f} | "
          f"today Rs.{tot['day_pnl']:+,.0f} | positions {tot['n']}/{limits.max_positions} | "
          f"drawdown {state.drawdown*100:.1f}%")
    if len(hdf):
        print(hdf[["symbol", "qty", "avg", "ltp", "pnl", "pnl_pct", "stop", "target", "days_held"]]
              .round(2).to_string(index=False))

    alerts = evaluate(hdf, tot, state, limits, PARAMS.max_holding) if len(hdf) else []
    print("\n--- ALERTS ---\n" + format_alerts(alerts))

    uni = load_universe(DEFAULT_UNIVERSE, start="2015-01-01", end=date.today().isoformat())
    opps = scan(uni, train_or_load(uni, PARAMS), limits, state)
    n_trade = int((opps["decision"] == "TRADE").sum()) if len(opps) else 0
    print(f"\n--- SCAN: {n_trade} TRADE / {len(opps) - n_trade} NO TRADE ---")
    if len(opps):
        print(opps[["symbol", "decision", "strength", "p_target_oos", "ev_delivery",
                    "ev_intraday_ref", "shares", "reasons"]].head(8).to_string(index=False))
        print("\n" + opportunity_card(opps.iloc[0]))

    if send:
        print("\nnotify:", notify(alerts, subject=f"Morning report {date.today()}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--notify", action="store_true", help="send alerts via configured channels")
    run(send=ap.parse_args().notify)
