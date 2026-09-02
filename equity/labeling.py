"""
equity/labeling.py
Triple-barrier labeling and trade-outcome simulation (long-only).

For a decision taken at the close of day t:
  entry  = open[t+1]                     (never the close you already saw)
  stop   = entry - stop_mult * ATR[t]
  target = entry + rr * (entry - stop)   (so the reward:risk of the setup is `rr`)

We then walk forward up to ``max_holding`` days using each day's high/low and
record which barrier is hit first. Conservative fills:
  * stop: if the bar gaps below the stop, fill at the (worse) open, else at stop;
  * if a single bar's range spans BOTH barriers, assume the stop hit first.

The SAME simulator is used to (a) create labels for the model and (b) execute
fills in the backtest -- so training outcomes and backtest outcomes are identical
by construction. Costs are applied on top by the backtester, not here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BarrierParams:
    stop_mult: float = 1.5      # stop distance = stop_mult * ATR
    rr: float = 3.0             # target distance = rr * stop distance  (>= 3 per mandate)
    max_holding: int = 10       # trading days


def _simulate(o, h, l, c, i, entry, stop, target, max_holding, n):
    """Return (exit_price, reason, days_held) for a long entered at open[i+1]."""
    stop_hit_first = "stop"
    for j in range(i + 1, min(i + max_holding, n - 1) + 1):
        days = j - i
        if l[j] <= stop:                       # adverse barrier (checked first)
            fill = o[j] if o[j] < stop else stop
            return fill, stop_hit_first, days
        if h[j] >= target:                     # favorable barrier
            return target, "target", days
    j = min(i + max_holding, n - 1)            # timeout -> exit at close
    return c[j], "timeout", j - i


def label_symbol(featured: pd.DataFrame, params: BarrierParams = BarrierParams()) -> pd.DataFrame:
    """Attach triple-barrier outcomes to each decision day.

    ``featured`` must contain ohlc + an ``atr`` column (from features.build_features).
    Returns a DataFrame indexed by decision day t with:
      entry, stop_dist, exit_reason, days_held, gross_ret, r_multiple, label(1=target).
    """
    o = featured["open"].to_numpy()
    h = featured["high"].to_numpy()
    l = featured["low"].to_numpy()
    c = featured["close"].to_numpy()
    atr = featured["atr"].to_numpy()
    n = len(featured)

    idx, entry_a, sd_a, reason_a, days_a, gross_a, r_a, lab_a = ([] for _ in range(8))
    for i in range(n - 1):
        a = atr[i]
        entry = o[i + 1]
        if not np.isfinite(a) or a <= 0 or not np.isfinite(entry) or entry <= 0:
            continue
        stop_dist = params.stop_mult * a
        stop = entry - stop_dist
        target = entry + params.rr * stop_dist
        exit_price, reason, days = _simulate(o, h, l, c, i, entry, stop, target,
                                             params.max_holding, n)
        idx.append(featured.index[i])
        entry_a.append(entry)
        sd_a.append(stop_dist)
        reason_a.append(reason)
        days_a.append(days)
        gross_a.append(exit_price / entry - 1.0)
        r_a.append((exit_price - entry) / stop_dist)   # realized R (gross, per share)
        lab_a.append(1 if reason == "target" else 0)

    return pd.DataFrame({
        "entry": entry_a, "stop_dist": sd_a, "exit_reason": reason_a,
        "days_held": days_a, "gross_ret": gross_a, "r_multiple": r_a, "label": lab_a,
    }, index=pd.Index(idx, name=featured.index.name))


def base_rate_summary(labels: pd.DataFrame) -> dict:
    """No-model base rates -- what taking *every* setup would look like (gross)."""
    n = len(labels)
    win = labels["label"].mean() if n else float("nan")
    wins = labels.loc[labels["label"] == 1, "r_multiple"]
    losses = labels.loc[labels["label"] == 0, "r_multiple"]
    return {
        "setups": int(n),
        "base_win_rate": round(float(win), 4),
        "avg_win_R": round(float(wins.mean()), 3) if len(wins) else None,
        "avg_loss_R": round(float(losses.mean()), 3) if len(losses) else None,
        "gross_expectancy_R": round(float(labels["r_multiple"].mean()), 4) if n else None,
        "reason_mix": labels["exit_reason"].value_counts(normalize=True).round(3).to_dict(),
    }
