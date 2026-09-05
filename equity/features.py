"""
equity/features.py
Causal daily features from OHLCV. Every value at day t uses only data up to and
including day t (the decision is taken at the close of t; entry is the open of
t+1). Nothing here looks forward -- that discipline is what keeps the walk-forward
AUC/expectancy honest.

Feature groups (deliberately compact; usefulness is tested later, not assumed):
  trend      dist_sma20/50/200, sma50_slope
  momentum   ret_5/10/20/60
  mean-rev   rsi_14, dist_52w_high, dist_52w_low
  vol        atr_pct, rv_20, vol_regime
  volume     rel_volume
  gap        gap_open
  market     mkt_ret_20, mkt_above_200  (added if a market series is supplied)
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

FEATURE_COLUMNS: List[str] = [
    "ret_5", "ret_10", "ret_20", "ret_60",
    "dist_sma20", "dist_sma50", "dist_sma200", "sma50_slope",
    "rsi_14", "dist_52w_high", "dist_52w_low",
    "atr_pct", "rv_20", "vol_regime",
    "rel_volume", "gap_open",
]
MARKET_FEATURES: List[str] = ["mkt_ret_20", "mkt_above_200"]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing
    avg_gain = gain.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100 - 100 / (1 + rs)


def average_true_range(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """ATR (Wilder). Uses only current/prior bars -> causal."""
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()


def build_features(df: pd.DataFrame, market: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Return df augmented with causal features + ``atr`` (absolute, for sizing)."""
    out = df.copy()
    close, high, low, vol = out["close"], out["high"], out["low"], out["volume"]

    for k in (5, 10, 20, 60):
        out[f"ret_{k}"] = close.pct_change(k)

    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    out["dist_sma20"] = close / sma20 - 1
    out["dist_sma50"] = close / sma50 - 1
    out["dist_sma200"] = close / sma200 - 1
    out["sma50_slope"] = sma50.pct_change(20)

    out["rsi_14"] = _rsi(close, 14)
    out["dist_52w_high"] = close / high.rolling(252).max() - 1
    out["dist_52w_low"] = close / low.rolling(252).min() - 1

    atr = average_true_range(out, 14)
    out["atr"] = atr
    out["atr_pct"] = atr / close
    ret1 = close.pct_change()
    out["rv_20"] = ret1.rolling(20).std()
    out["vol_regime"] = out["rv_20"] / ret1.rolling(60).std()

    out["rel_volume"] = vol / vol.rolling(20).mean()
    out["gap_open"] = out["open"] / close.shift(1) - 1  # known at close t (uses today's open)

    if market is not None:
        m = market["close"].reindex(out.index).ffill()
        out["mkt_ret_20"] = m.pct_change(20)
        out["mkt_above_200"] = (m > m.rolling(200).mean()).astype(float)

    return out


def feature_list(with_market: bool) -> List[str]:
    return FEATURE_COLUMNS + (MARKET_FEATURES if with_market else [])
