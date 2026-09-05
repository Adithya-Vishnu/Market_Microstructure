"""Unit tests for the equity system's pure rule logic: costs, sizing, gates, exits."""
import pytest

from equity.costs import BrokerageTier, CostConfig, breakeven_move_pct, round_trip
from equity.risk import PortfolioState, RiskLimits, check_setup, exit_rule, size_position


# --------------------------------------------------------------------------- #
# costs
# --------------------------------------------------------------------------- #
def test_brokerage_tier_clamps():
    t = BrokerageTier(pct=0.001, cap=20.0, minimum=5.0)
    assert t.charge(1000) == 5.0        # 0.1% = 1 -> floor 5
    assert t.charge(10_000) == 10.0     # 0.1% = 10
    assert t.charge(100_000) == 20.0    # capped
    assert t.charge(0) == 0.0


def test_dp_charge_only_on_delivery_sell():
    d = round_trip(3000, 3000, "delivery", include_slippage=False)
    i = round_trip(3000, 3000, "intraday", include_slippage=False)
    assert d.dp == CostConfig().dp_charge
    assert i.dp == 0.0
    assert d.total > i.total             # delivery is the expensive segment at this size


def test_breakeven_delivery_much_higher_than_intraday():
    be_d = breakeven_move_pct(3000, "delivery")
    be_i = breakeven_move_pct(3000, "intraday")
    assert be_d > 4 * be_i               # ~1.2% vs ~0.2%


def test_stt_intraday_sell_only():
    b = round_trip(3000, 0, "intraday", include_slippage=False)   # buy leg only
    assert b.stt == 0.0


# --------------------------------------------------------------------------- #
# position sizing (mandate examples)
# --------------------------------------------------------------------------- #
def test_sizing_mandate_example():
    # entry 150, stop 146 -> risk/share 4; max risk 80 -> 20 shares = Rs.3000 capital
    s = size_position(150, 146, RiskLimits(risk_budget=80))
    assert s.ok and s.shares == 20 and s.position_value == 3000 and s.planned_risk == 80


def test_sizing_by_risk_budget():
    s = size_position(150, 146, RiskLimits(risk_budget=75))
    assert s.shares == 18 and s.planned_risk == 72 and s.reason == "sized by risk budget"


def test_sizing_capped_by_capital():
    s = size_position(100, 99.5, RiskLimits(risk_budget=75, max_capital=3000))
    assert s.shares == 30 and s.position_value == 3000 and s.reason == "capped by max capital"


def test_one_share_breaches_budget_is_no_trade():
    s = size_position(3975, 3891.73, RiskLimits(risk_budget=75))
    assert not s.ok and s.shares == 0 and "one share" in s.reason


def test_invalid_stop_is_no_trade():
    assert not size_position(100, 100, RiskLimits()).ok
    assert not size_position(100, 105, RiskLimits()).ok


# --------------------------------------------------------------------------- #
# hard gates
# --------------------------------------------------------------------------- #
def _ok_state():
    return PortfolioState(open_positions=0, trades_today=0, pnl_today=0, pnl_week=0,
                          equity=10_000, peak_equity=10_000)


def test_gate_passes_clean_setup():
    d = check_setup(entry=150, stop=146, target=162, ev_rupees=10, turnover_cr=100, state=_ok_state())
    assert d.trade and d.reasons == []


def test_gate_rr_exact_three_passes_float_tolerance():
    entry, stop = 100.0, 100.0 - 1.5 * 0.7
    target = entry + 3.0 * (entry - stop)           # can round to 2.999...
    d = check_setup(entry, stop, target, ev_rupees=10, turnover_cr=100, state=_ok_state())
    assert not any("R:R" in r for r in d.reasons)


@pytest.mark.parametrize("kw,needle", [
    (dict(target=158), "R:R"),                     # 2:1 only
    (dict(ev_rupees=-1), "expected value"),
    (dict(turnover_cr=1), "liquidity"),
])
def test_gate_rejects(kw, needle):
    base = dict(entry=150, stop=146, target=162, ev_rupees=10, turnover_cr=100, state=_ok_state())
    base.update(kw)
    d = check_setup(**base)
    assert not d.trade and any(needle in r for r in d.reasons)


def test_gate_portfolio_limits():
    st = _ok_state(); st.open_positions = 3
    assert not check_setup(150, 146, 162, 10, 100, st, RiskLimits(max_positions=3)).trade
    st = _ok_state(); st.pnl_today = -200
    assert not check_setup(150, 146, 162, 10, 100, st, RiskLimits(max_daily_loss=150)).trade
    st = _ok_state(); st.equity = 8_500   # 15% drawdown
    assert not check_setup(150, 146, 162, 10, 100, st, RiskLimits(max_drawdown=0.10)).trade


# --------------------------------------------------------------------------- #
# exits
# --------------------------------------------------------------------------- #
def test_exit_rules():
    assert exit_rule(99, stop=100, target=120, days_held=1, max_holding=20) == "STOP_HIT"
    assert exit_rule(121, stop=100, target=120, days_held=1, max_holding=20) == "TARGET_HIT"
    assert exit_rule(110, stop=100, target=120, days_held=20, max_holding=20) == "MAX_HOLDING_REACHED"
    assert exit_rule(110, stop=100, target=120, days_held=5, max_holding=20) is None
