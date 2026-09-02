"""
equity/costs.py
Indian equity transaction-cost model (NSE, Groww) for realistic backtesting.

At a position size of ~Rs.3,000 transaction costs are a *first-order* effect, not
a rounding error, so the backtester must charge every leg fully. This module is
the single source of truth for those charges.

IMPORTANT -- verify the rates against your own Groww contract notes and update
:class:`CostConfig`. Rates change and vary by segment/exchange; the defaults
below are the 2026 published schedule and are deliberately on the realistic-to-
conservative side. Sources:
  - https://groww.in/pricing
  - https://groww.in/trade-api  (segments/products)
(As of 2026-09: equity *delivery* brokerage Rs.0; *intraday* Rs.20 or 0.03%/order
whichever lower; the flat DP charge on every delivery *sell* is the dominant cost
at small size.)

Everything here is deterministic and unit-tested. No network, no orders.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Segment = Literal["intraday", "delivery"]


@dataclass(frozen=True)
class BrokerageTier:
    """Per-executed-order brokerage = clamp(pct*value, min .. cap)."""
    pct: float          # fraction of order value
    cap: float          # rupee cap per order (0 => no cap)
    minimum: float      # rupee floor per order

    def charge(self, order_value: float) -> float:
        if order_value <= 0:
            return 0.0
        c = self.pct * order_value
        if self.cap > 0:
            c = min(c, self.cap)
        return max(c, self.minimum)


@dataclass(frozen=True)
class CostConfig:
    """All statutory + broker charges, per segment. Edit to match your account."""
    # ---- brokerage (per executed order) ----
    delivery_brokerage: BrokerageTier = BrokerageTier(pct=0.0, cap=0.0, minimum=0.0)
    intraday_brokerage: BrokerageTier = BrokerageTier(pct=0.0003, cap=20.0, minimum=0.0)

    # ---- STT / CTT (Securities Transaction Tax) ----
    stt_delivery: float = 0.001       # 0.10% on BUY and SELL
    stt_intraday_sell: float = 0.00025  # 0.025% on SELL leg only

    # ---- exchange transaction charge (NSE equity, on turnover each leg) ----
    exch_delivery: float = 0.0000322  # 0.00322%
    exch_intraday: float = 0.0000689  # 0.00689%

    # ---- SEBI turnover fee (Rs.10 / crore, each leg) ----
    sebi: float = 0.000001            # 0.0001%

    # ---- stamp duty (BUY leg only) ----
    stamp_delivery: float = 0.00015   # 0.015%
    stamp_intraday: float = 0.00003   # 0.003%

    # ---- GST (on brokerage + exchange txn + SEBI + DP) ----
    gst: float = 0.18

    # ---- DP / demat debit charge: flat, per scrip, on every DELIVERY SELL ----
    dp_charge: float = 22.5           # ~Rs.16.5 Groww + ~Rs.3.5 depository + GST on Groww part
    dp_min_value: float = 100.0       # waived below this debit value

    # ---- slippage assumption (fraction of price, applied each leg) ----
    slippage: float = 0.0005          # 5 bps/leg default; override per liquidity in backtest


@dataclass
class CostBreakdown:
    brokerage: float = 0.0
    stt: float = 0.0
    exchange: float = 0.0
    sebi: float = 0.0
    stamp: float = 0.0
    dp: float = 0.0
    gst: float = 0.0
    slippage: float = 0.0

    @property
    def total(self) -> float:
        return (self.brokerage + self.stt + self.exchange + self.sebi
                + self.stamp + self.dp + self.gst + self.slippage)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["total"] = self.total
        return {k: round(v, 4) for k, v in d.items()}


def round_trip(
    buy_value: float,
    sell_value: float,
    segment: Segment,
    cfg: CostConfig = CostConfig(),
    include_slippage: bool = True,
) -> CostBreakdown:
    """Full round-trip (buy + sell) charges for one position. Values in rupees."""
    b = CostBreakdown()
    if segment == "delivery":
        b.brokerage = cfg.delivery_brokerage.charge(buy_value) + cfg.delivery_brokerage.charge(sell_value)
        b.stt = cfg.stt_delivery * (buy_value + sell_value)
        b.exchange = cfg.exch_delivery * (buy_value + sell_value)
        b.stamp = cfg.stamp_delivery * buy_value
        b.dp = cfg.dp_charge if sell_value >= cfg.dp_min_value else 0.0
    elif segment == "intraday":
        b.brokerage = cfg.intraday_brokerage.charge(buy_value) + cfg.intraday_brokerage.charge(sell_value)
        b.stt = cfg.stt_intraday_sell * sell_value
        b.exchange = cfg.exch_intraday * (buy_value + sell_value)
        b.stamp = cfg.stamp_intraday * buy_value
        b.dp = 0.0
    else:
        raise ValueError(f"unknown segment: {segment!r}")

    b.sebi = cfg.sebi * (buy_value + sell_value)
    b.gst = cfg.gst * (b.brokerage + b.exchange + b.sebi + b.dp)
    if include_slippage:
        b.slippage = cfg.slippage * (buy_value + sell_value)
    return b


def breakeven_move_pct(
    position_value: float,
    segment: Segment,
    cfg: CostConfig = CostConfig(),
    include_slippage: bool = True,
) -> float:
    """Fraction the price must rise, round-trip, just to cover costs (flat trade
    approximation: buy_value == sell_value == position_value)."""
    if position_value <= 0:
        return float("inf")
    cost = round_trip(position_value, position_value, segment, cfg, include_slippage).total
    return cost / position_value


def _demo() -> None:
    cfg = CostConfig()
    for pos in (3000.0,):
        print(f"\n===== Round-trip costs on a Rs.{pos:,.0f} position (flat trade) =====")
        for seg in ("intraday", "delivery"):
            b = round_trip(pos, pos, seg, cfg)  # includes slippage
            be = breakeven_move_pct(pos, seg, cfg)
            be_no_slip = breakeven_move_pct(pos, seg, cfg, include_slippage=False)
            print(f"\n[{seg}]  total = Rs.{b.total:6.2f}   "
                  f"breakeven move = {be*100:.3f}%  (ex-slippage {be_no_slip*100:.3f}%)")
            for k, v in b.as_dict().items():
                if k != "total":
                    print(f"     {k:<10} Rs.{v:7.3f}")
            # what this means vs the asymmetric-risk budget
            risk_budget = 75.0
            print(f"     -> costs are {b.total/risk_budget*100:.0f}% of a Rs.75 risk budget; "
                  f"a 1:3 setup targeting Rs.225 gives up {b.total/225*100:.0f}% of gross target to costs")


if __name__ == "__main__":
    _demo()
