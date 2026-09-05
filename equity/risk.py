"""
equity/risk.py
Position sizing + HARD risk limits. Pure functions, deterministic, unit-testable.

These rules are enforced by code, never by judgement. If any check fails the
answer is NO TRADE. Nothing here places orders.

Sizing (per the mandate):
    risk_per_share = entry - stop
    shares         = floor(risk_budget / risk_per_share)
    then cap shares so shares * entry <= max_capital
    if shares == 0  ->  NO TRADE  (even one share would breach the risk budget)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class RiskLimits:
    max_capital: float = 3000.0        # max Rs. allocated per position
    risk_budget: float = 75.0          # max planned PRICE loss per trade (Rs.)
    min_rr: float = 3.0                # minimum reward:risk
    max_positions: int = 3             # simultaneous open positions
    max_trades_per_day: int = 2
    max_daily_loss: float = 150.0      # Rs. -> halt new trades for the day
    max_weekly_loss: float = 300.0     # Rs. -> halt for the week
    max_drawdown: float = 0.10         # 10% of peak equity -> halt
    min_turnover_cr: float = 25.0      # Rs. crore median daily turnover (liquidity)
    max_single_name_pct: float = 0.40  # concentration cap (of portfolio value)
    min_ev_rupees: float = 0.0         # EV after costs must exceed this


@dataclass
class PositionSize:
    shares: int
    position_value: float
    planned_risk: float
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.shares > 0


def size_position(entry: float, stop: float, limits: RiskLimits = RiskLimits()) -> PositionSize:
    """Risk-based sizing capped by max_capital. Returns shares==0 for NO TRADE."""
    if entry <= 0 or stop <= 0 or stop >= entry:
        return PositionSize(0, 0.0, 0.0, "invalid entry/stop (stop must be below entry)")
    risk_per_share = entry - stop
    shares = math.floor(limits.risk_budget / risk_per_share)
    if shares < 1:
        return PositionSize(0, 0.0, 0.0,
                            f"one share risks Rs.{risk_per_share:.2f} > budget Rs.{limits.risk_budget:.0f}")
    max_by_capital = math.floor(limits.max_capital / entry)
    if max_by_capital < 1:
        return PositionSize(0, 0.0, 0.0, f"one share (Rs.{entry:.2f}) exceeds max capital")
    if shares > max_by_capital:
        shares = max_by_capital
        reason = "capped by max capital"
    else:
        reason = "sized by risk budget"
    return PositionSize(shares, shares * entry, shares * risk_per_share, reason)


@dataclass
class PortfolioState:
    open_positions: int = 0
    trades_today: int = 0
    pnl_today: float = 0.0
    pnl_week: float = 0.0
    equity: float = 0.0
    peak_equity: float = 0.0

    @property
    def drawdown(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, 1.0 - self.equity / self.peak_equity)


@dataclass
class Decision:
    trade: bool
    reasons: List[str] = field(default_factory=list)   # why rejected (empty if ok)


def check_setup(
    entry: float, stop: float, target: float,
    ev_rupees: float, turnover_cr: float,
    state: PortfolioState, limits: RiskLimits = RiskLimits(),
) -> Decision:
    """All hard gates for a *new* trade. Any failure => NO TRADE."""
    reasons: List[str] = []
    if stop >= entry or stop <= 0:
        reasons.append("no valid stop-loss below entry")
    rr = (target - entry) / (entry - stop) if entry > stop else 0.0
    if rr < limits.min_rr - 1e-9:  # tolerance: target = entry + rr*dist can round to 2.999...
        reasons.append(f"R:R {rr:.2f} < minimum {limits.min_rr:.1f}")
    sz = size_position(entry, stop, limits)
    if not sz.ok:
        reasons.append(f"sizing: {sz.reason}")
    if ev_rupees <= limits.min_ev_rupees:
        reasons.append(f"expected value after costs Rs.{ev_rupees:+.1f} not positive")
    if turnover_cr < limits.min_turnover_cr:
        reasons.append(f"liquidity {turnover_cr:.0f} cr < {limits.min_turnover_cr:.0f} cr")
    if state.open_positions >= limits.max_positions:
        reasons.append(f"max positions ({limits.max_positions}) reached")
    if state.trades_today >= limits.max_trades_per_day:
        reasons.append(f"max trades/day ({limits.max_trades_per_day}) reached")
    if state.pnl_today <= -limits.max_daily_loss:
        reasons.append(f"daily loss limit hit (Rs.{state.pnl_today:+.0f})")
    if state.pnl_week <= -limits.max_weekly_loss:
        reasons.append(f"weekly loss limit hit (Rs.{state.pnl_week:+.0f})")
    if state.drawdown >= limits.max_drawdown:
        reasons.append(f"drawdown {state.drawdown*100:.1f}% >= {limits.max_drawdown*100:.0f}% halt")
    return Decision(trade=not reasons, reasons=reasons)


def exit_rule(ltp: float, stop: Optional[float], target: Optional[float],
              days_held: int, max_holding: int) -> Optional[str]:
    """Rule-based exit for an OPEN holding. Returns the triggered rule or None."""
    if stop is not None and ltp <= stop:
        return "STOP_HIT"
    if target is not None and ltp >= target:
        return "TARGET_HIT"
    if days_held >= max_holding:
        return "MAX_HOLDING_REACHED"
    return None
